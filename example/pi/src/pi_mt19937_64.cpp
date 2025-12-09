#include <mckl/random/u01_distribution.hpp>
#include <chrono>
#include <cstdint>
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
        } else if (a == "--help" || a == "-h") {
            std::cout << "Usage: ./random_pi_mt19937_64 [--samples N] "
                         "[--threads t1,t2] [--repeats R] [--seed S]\n";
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
};

Row run_pi(std::size_t threads, int run_idx, const Options &opts)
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
            mckl::U01Distribution<double> u01;
            for (std::uint64_t i = 0; i < iters; ++i) {
                double x = u01(rng);
                double y = u01(rng);
                double inside = (x * x + y * y <= 1.0) ? 4.0 : 0.0;
                locals[t].add(inside);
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

    Row r;
    r.threads = worker_count;
    r.run = run_idx;
    r.samples = samples;
    r.elapsed_ms = elapsed_ms;
    r.throughput = throughput;
    r.estimate = agg.mean();
    r.variance = agg.variance();
    return r;
}

void print_row(const Row &row)
{
    std::cout << "pi_mt19937_64,"
              << row.threads << ","
              << row.run << ","
              << row.samples << ","
              << std::fixed << std::setprecision(4) << row.elapsed_ms << ","
              << std::fixed << std::setprecision(2) << row.throughput << ","
              << std::fixed << std::setprecision(6) << row.estimate << ","
              << std::fixed << std::setprecision(6) << row.variance << "\n";
}
} // namespace

int main(int argc, char **argv)
{
    try {
        Options opts = parse_args(argc, argv);
        std::cout
            << "section,threads,run,samples,elapsed_ms,throughput,estimate,variance\n";
        for (std::size_t t : opts.threads) {
            for (int run = 0; run < opts.repeats; ++run) {
                print_row(run_pi(t, run, opts));
            }
        }
    } catch (const std::exception &e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
