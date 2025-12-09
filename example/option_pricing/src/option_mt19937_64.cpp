#include <mckl/random/u01_distribution.hpp>
#include <chrono>
#include <cstdint>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {
struct Options {
    std::uint64_t samples = 1'000'000;
    std::vector<std::size_t> threads{1};
    int repeats = 3;
    std::uint64_t seed = 123456789ULL;
    // Black–Scholes params
    double S0 = 100.0;
    double K = 100.0;
    double r = 0.05;
    double sigma = 0.20;
    double T = 1.0;
};

struct Welford {
    void add(double value)
    {
        ++count_;
        double delta = value - mean_;
        mean_ += delta / static_cast<double>(count_);
        double delta2 = value - mean_;
        m2_ += delta * delta2;
    }

    void merge(const Welford &other)
    {
        if (other.count_ == 0)
            return;
        if (count_ == 0) {
            *this = other;
            return;
        }
        double total = static_cast<double>(count_ + other.count_);
        double delta = other.mean_ - mean_;
        mean_ += delta * (static_cast<double>(other.count_) / total);
        m2_ += other.m2_ +
            delta * delta *
                (static_cast<double>(count_) *
                    static_cast<double>(other.count_) / total);
        count_ += other.count_;
    }

    double mean() const { return mean_; }

    double variance() const
    {
        return count_ > 1 ? m2_ / static_cast<double>(count_ - 1) : 0.0;
    }

    std::uint64_t count() const { return count_; }

  private:
    double mean_ = 0.0;
    double m2_ = 0.0;
    std::uint64_t count_ = 0;
};

Options parse_args(int argc, char **argv)
{
    Options opts;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto require_value = [&](const char *name) {
            if (i + 1 >= argc)
                throw std::runtime_error(std::string("missing value after ") +
                    name);
            return std::string(argv[++i]);
        };
        if (a == "--samples") {
            opts.samples = std::stoull(require_value("--samples"));
        } else if (a == "--threads") {
            std::stringstream ss(require_value("--threads"));
            std::string token;
            opts.threads.clear();
            while (std::getline(ss, token, ',')) {
                if (!token.empty())
                    opts.threads.push_back(
                        static_cast<std::size_t>(std::stoul(token)));
            }
            if (opts.threads.empty())
                opts.threads.push_back(1);
        } else if (a == "--repeats") {
            opts.repeats = std::stoi(require_value("--repeats"));
        } else if (a == "--seed") {
            opts.seed = std::stoull(require_value("--seed"));
        } else if (a == "--S0") {
            opts.S0 = std::stod(require_value("--S0"));
        } else if (a == "--K") {
            opts.K = std::stod(require_value("--K"));
        } else if (a == "--r") {
            opts.r = std::stod(require_value("--r"));
        } else if (a == "--sigma") {
            opts.sigma = std::stod(require_value("--sigma"));
        } else if (a == "--T") {
            opts.T = std::stod(require_value("--T"));
        } else if (a == "--help" || a == "-h") {
            std::cout << "Usage: ./random_option_mt19937_64 [--samples N] "
                         "[--threads t1,t2] [--repeats R] [--seed S] "
                         "[--S0 v] [--K v] [--r v] [--sigma v] [--T v]\n";
            std::exit(0);
        }
    }
    return opts;
}

struct Row {
    std::size_t threads;
    int run;
    std::uint64_t samples;
    double elapsed_ms;
    double throughput;
    double estimate;
    double variance;
    double analytic;
    double abs_error;
};

double analytic_call(const Options &o)
{
    double d1 = (std::log(o.S0 / o.K) +
                    (o.r + 0.5 * o.sigma * o.sigma) * o.T) /
        (o.sigma * std::sqrt(o.T));
    double d2 = d1 - o.sigma * std::sqrt(o.T);
    auto ncdf = [](double x) {
        return 0.5 * (1.0 + std::erf(x / std::sqrt(2.0)));
    };
    return o.S0 * ncdf(d1) - o.K * std::exp(-o.r * o.T) * ncdf(d2);
}

Row run_option(std::size_t threads, int run_idx, const Options &opts)
{
    const std::uint64_t samples = opts.samples;
    const std::size_t worker_count = threads == 0 ? 1 : threads;
    const std::uint64_t per_thread = samples / worker_count;
    const std::uint64_t remainder = samples % worker_count;

    std::vector<std::thread> workers;
    std::vector<Welford> locals(worker_count);

    auto start = std::chrono::steady_clock::now();
    for (std::size_t t = 0; t < worker_count; ++t) {
        std::uint64_t iters = per_thread + (t < remainder ? 1 : 0);
        workers.emplace_back([&, t, iters]() {
            std::mt19937_64 rng(opts.seed + static_cast<std::uint64_t>(t));
            std::normal_distribution<double> norm(0.0, 1.0);
            for (std::uint64_t i = 0; i < iters; ++i) {
                double Z = norm(rng);
                double ST = opts.S0 *
                    std::exp((opts.r - 0.5 * opts.sigma * opts.sigma) * opts.T +
                        opts.sigma * std::sqrt(opts.T) * Z);
                double payoff = std::max(ST - opts.K, 0.0);
                double discounted = std::exp(-opts.r * opts.T) * payoff;
                locals[t].add(discounted);
            }
        });
    }

    for (auto &w : workers)
        w.join();
    auto end = std::chrono::steady_clock::now();

    Welford agg;
    for (const auto &loc : locals)
        agg.merge(loc);

    double elapsed_ms = std::chrono::duration<double, std::milli>(end - start)
                            .count();
    double throughput =
        samples / (elapsed_ms <= 0.0 ? 1.0 : elapsed_ms / 1000.0);
    double analytic = analytic_call(opts);

    Row r;
    r.threads = worker_count;
    r.run = run_idx;
    r.samples = samples;
    r.elapsed_ms = elapsed_ms;
    r.throughput = throughput;
    r.estimate = agg.mean();
    r.variance = agg.variance();
    r.analytic = analytic;
    r.abs_error = std::abs(agg.mean() - analytic);
    return r;
}

void print_row(const Row &row)
{
    std::cout << "bs_call_mt19937_64,"
              << row.threads << ","
              << row.run << ","
              << row.samples << ","
              << std::fixed << std::setprecision(4) << row.elapsed_ms << ","
              << std::fixed << std::setprecision(2) << row.throughput << ","
              << std::fixed << std::setprecision(6) << row.estimate << ","
              << std::fixed << std::setprecision(6) << row.variance << ","
              << std::fixed << std::setprecision(6) << row.analytic << ","
              << std::fixed << std::setprecision(6) << row.abs_error << "\n";
}
} // namespace

int main(int argc, char **argv)
{
    try {
        Options opts = parse_args(argc, argv);
        std::cout << "section,threads,run,samples,elapsed_ms,throughput,"
                     "estimate,variance,analytic,abs_error\n";
        for (std::size_t t : opts.threads) {
            for (int run = 0; run < opts.repeats; ++run) {
                print_row(run_option(t, run, opts));
            }
        }
    } catch (const std::exception &e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
