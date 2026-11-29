// A queue between two threads (design doc: Architecture; `macinfer serve`): the engine thread
// puts the updates of a request in, and the HTTP thread that answers the request takes them
// out, waiting at most a given time so it can send a keep-alive line meanwhile.
#pragma once

#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <optional>

namespace macinfer::server {

template <class T> class Channel {
public:
    // False when the channel is closed: nobody reads any more.
    bool push(T value) {
        {
            const std::lock_guard lock(mutex_);
            if (closed_) {
                return false;
            }
            items_.push_back(std::move(value));
        }
        ready_.notify_one();
        return true;
    }

    // The next item, or nothing when the time runs out or the channel is closed and empty.
    std::optional<T> pop(std::chrono::milliseconds wait) {
        std::unique_lock lock(mutex_);
        ready_.wait_for(lock, wait, [&] { return !items_.empty() || closed_; });
        if (items_.empty()) {
            return std::nullopt;
        }
        T value = std::move(items_.front());
        items_.pop_front();
        return value;
    }

    void close() {
        {
            const std::lock_guard lock(mutex_);
            closed_ = true;
        }
        ready_.notify_all();
    }

    bool closed() const {
        const std::lock_guard lock(mutex_);
        return closed_;
    }

private:
    mutable std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<T> items_;
    bool closed_ = false;
};

} // namespace macinfer::server
