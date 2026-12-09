#pragma once

#include <cuda_runtime.h>
#include <atomic>
#include <cstdlib>
#include <functional>
#include <thread>
#include <utility>

namespace strata::core {

// Instrumented cudaGraphLaunch may block until device work completes. A graph
// which waits for CPU doorbells must therefore launch outside its service thread.
// The caller still services exactly the same graph and observes the real launch
// error before synchronizing or publishing its output.
class HostGraphLaunch {
public:
    HostGraphLaunch(cudaGraphExec_t graph, cudaStream_t stream, int device,
                    bool threaded, std::function<void()> release_waits)
        : HostGraphLaunch(&graph, 1, stream, device, threaded, std::move(release_waits)) {}

    HostGraphLaunch(const cudaGraphExec_t* graphs, int n_graphs, cudaStream_t stream, int device,
                    bool threaded, std::function<void()> release_waits)
        : stream_(stream), release_waits_(std::move(release_waits)) {
        const int count = (graphs != nullptr && n_graphs > 0) ? (n_graphs <= 8 ? n_graphs : 8) : 0;
        for (int i = 0; i < count; ++i) graphs_[i] = graphs[i];
        n_graphs_ = count;
        if (threaded) {
            pending_.store(true);
            worker_ = std::thread([this, device] {
                auto error = cudaSetDevice(device);
                for (int i = 0; i < n_graphs_ && error == cudaSuccess; ++i) {
                    error = cudaGraphLaunch(graphs_[i], stream_);
                }
                static const bool extra_flush = [] {
                    const char* v = std::getenv("STRATA_HGL_EXTRA_FLUSH");
                    return v != nullptr && v[0] == '1';
                }();
                if (extra_flush && error == cudaSuccess && n_graphs_ > 0) {
                    (void) cudaStreamQuery(stream_);
                }
                error_ = error;
                pending_.store(false, std::memory_order_release);
            });
        } else {
            cudaError_t error = cudaSuccess;
            for (int i = 0; i < n_graphs_ && error == cudaSuccess; ++i) {
                error = cudaGraphLaunch(graphs_[i], stream_);
            }
            error_ = error;
        }
    }
    HostGraphLaunch(const HostGraphLaunch&) = delete;
    HostGraphLaunch& operator=(const HostGraphLaunch&) = delete;

    ~HostGraphLaunch() {
        // On an early service failure, release the GPU's mapped waits before
        // joining a launcher that may be blocked behind those waits.
        if (worker_.joinable() && !finished_) release_waits_();
        if (worker_.joinable()) worker_.join();
    }

    bool pending() const { return pending_.load(std::memory_order_acquire); }
    cudaError_t status() const { return pending() ? cudaSuccess : error_; }
    cudaError_t query() const {
        if (pending()) return cudaErrorNotReady;
        if (error_ != cudaSuccess) return error_;
        return cudaStreamQuery(stream_);
    }
    cudaError_t finish() {
        if (worker_.joinable()) worker_.join();
        finished_ = true;
        return error_;
    }

private:
    cudaStream_t stream_;
    std::function<void()> release_waits_;
    cudaGraphExec_t graphs_[8] = {};
    int n_graphs_ = 0;
    std::atomic<bool> pending_{false};
    cudaError_t error_ = cudaSuccess;
    std::thread worker_;
    bool finished_ = false;
};

} // namespace strata::core
