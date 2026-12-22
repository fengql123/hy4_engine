#pragma once
// Only linked into backend-benchmark, never the production runtime.
// The Part A image stores all per-layer regions, including the index, for
// aligned groups. A subsequent real prompt supplies the next hidden state.
#include "model/Model.hpp"
#include "ops/PageStorage.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include <CommonCrypto/CommonDigest.h>
#include <filesystem>
#include <fstream>
#include <cstring>
#include <memory>
#include <optional>
#include <unistd.h>

namespace splash::benchmark {
// For comparison with the serial replay, only the restored prefix
// determines which history windows are represented in the trace.
inline std::optional<uint32_t> chooserHistory;
class SavedPrefix {
  static constexpr uint32_t chunk = SPLASH_PREFILL_TOKEN_BUDGET;
  static_assert(chunk % kv::kPageTokens == 0);
  using Hash = std::array<unsigned char, CC_SHA256_DIGEST_LENGTH>;
  uint32_t rows_ = 0, restored_ = 0;
  uint64_t request_ = 0;
  std::filesystem::path base_;
  std::ifstream image_;
  uint32_t last_=0, saved_=0;
  bool split_=false, final_=false;
  std::span<const uint32_t> prompt_;
  double restoreMs_=0, writeMs_=0;
  using Timer=std::chrono::steady_clock;
  static double elapsed(Timer::time_point start) {
    return std::chrono::duration<double,std::milli>(Timer::now()-start).count();
  }
  CC_SHA256_CTX digest_{};
  // The saved image contains many short page regions. Read contiguous
  // pieces from the same immutable file and scatter them to fresh pages.
  // Keep only one piece and recompute the keyed digest on every restore.
  static constexpr size_t burst=4*1024*1024;
  std::unique_ptr<char[]> buffer_;
  size_t offset_=0,valid_=0;
  uint64_t remaining_=0;
  void restorePart(std::span<std::byte> part) {
    while (!part.empty()) {
      if (offset_==valid_) {
        if (!remaining_) throw std::runtime_error("short prefix body");
        if (!buffer_) buffer_=std::make_unique_for_overwrite<char[]>(burst);
        valid_=std::min<uint64_t>(burst,remaining_);
        offset_=0;
        image_.read(buffer_.get(),valid_);
        if (!image_) throw std::runtime_error("short prefix read");
        CC_SHA256_Update(&digest_,buffer_.get(),valid_);
        remaining_-=valid_;
      }
      const auto n=std::min(part.size(),valid_-offset_);
      std::memcpy(part.data(),buffer_.get()+offset_,n);
      offset_+=n;
      part=part.subspan(n);
    }
  }

public:
  void begin(std::filesystem::path base, uint64_t id, uint32_t rows,
             std::span<const uint32_t> prompt={}) {
    if (rows % chunk) throw std::invalid_argument("unaligned history");
    if (!prompt.empty() && prompt.size()<rows) throw std::invalid_argument("short history prompt");
    prompt_=prompt;
    rows_ = rows;
    restored_ = 0;
    request_ = id;
    base_ = std::move(base);
  }
  // Long cold requests cross GPU holds. The next hold replays only the
  // completed pages of the same prompt, using the Part A checksum format.
  void segment(uint64_t id,uint32_t first,uint32_t last,uint32_t length,
               std::span<const uint32_t> prompt,std::filesystem::path directory={}) {
    if (first>=last || last>length || last%chunk || prompt.size()!=last)
      throw std::invalid_argument("bad cold segment");
    auto dir=directory.empty() ? std::filesystem::current_path()/"build"/("cold-int-"+std::to_string(length)) : directory;
    std::filesystem::create_directories(dir);
    begin(dir,id,first,prompt);
    saved_=first;
    last_=last;
    split_=true;
    // A measured cold request discards its last chunk. A public text
    // checkpoint needs it for the question appended in the next run.
    final_=directory.empty() && last==length;
    writeMs_=restoreMs_=0;
  }
  void capture(kv::PageStorage &kv,const ModelBatchItem &item) {
    if (!split_ || item.requestId!=request_ || item.logicalPosition<rows_) return;
    auto started=Timer::now();
    if (item.logicalPosition!=saved_ || item.tokenCount!=chunk || item.pageSources)
      throw std::runtime_error("unexpected cold checkpoint geometry");
    saved_+=chunk;
    if (final_) return;
    auto name=base_/std::to_string(saved_);
    auto file=name.string()+".part."+std::to_string(getpid());
    std::ofstream out(file,std::ios::binary);
    auto key=name.string();
    Hash bytes{};
    CC_SHA256_CTX context{};
    CC_SHA256_Init(&context);
    CC_SHA256_Update(&context,key.data(),key.size());
    for (uint32_t pos=saved_-chunk;pos<saved_;pos+=kv::kPageTokens) {
      auto page=item.pageTable[pos/kv::kPageTokens];
      if (kv.form(page)!=kv::PageForm::Full) throw std::runtime_error("partial cold page");
      for (auto span:kv.spans(page)) {
        out.write(reinterpret_cast<const char *>(span.data()),span.size());
        CC_SHA256_Update(&context,span.data(),span.size());
      }
    }
    CC_SHA256_Final(bytes.data(),&context);
    out.write(reinterpret_cast<const char *>(bytes.data()),bytes.size());
    out.close();
    if (!out.good()) throw std::runtime_error("cold checkpoint write failed");
    if (std::filesystem::exists(name)) {
      std::ifstream old(name,std::ios::binary);
      Hash previous{};
      old.seekg(-std::streamoff(previous.size()),std::ios::end);
      old.read(reinterpret_cast<char *>(previous.data()),previous.size());
      if (!old || previous!=bytes) throw std::runtime_error("cold segment changed across boots");
    } else std::filesystem::create_hard_link(file,name);
    std::filesystem::remove(file);
    writeMs_+=elapsed(started);
  }
  void finish() {
    if (split_) {
      if (saved_!=last_) throw std::runtime_error("short cold segment");
      std::printf("MEASURED segment start %u end %u restore_ms %.6f save_ms %.6f\n",
                  rows_,last_,restoreMs_,writeMs_);
      split_=false;
    }
    prompt_={};
    if (restored_ != rows_ || image_.is_open()) throw std::runtime_error("short history");
    request_ = 0;
  }
  bool restore(kv::PageStorage &kv, const ModelBatchItem &item) {
    if (item.requestId != request_ || item.logicalPosition >= rows_) return false;
    auto started=Timer::now();
    const auto end = item.logicalPosition + item.tokenCount;
    if (end > rows_ || item.logicalPosition != restored_ || item.pageSources ||
        end % kv::kPageTokens || end / kv::kPageTokens > item.pageTable.size())
      throw std::runtime_error("unexpected history schedule");
    for (size_t i=0; i<item.inputTokens.size(); ++i)
      if (item.inputTokens[i]!=(prompt_.empty()?1+(restored_+i)%16:prompt_[restored_+i]))
        throw std::invalid_argument("unexpected history tokens");
    while (restored_ < end) {
      if (restored_ % chunk == 0) {
        auto file = (base_ / std::to_string(restored_ + chunk)).string();
        image_.open(file, std::ios::binary);
        if (!image_) throw std::runtime_error("missing fixed prefix");
        const auto bytes=std::filesystem::file_size(file);
        if (bytes<=Hash{}.size()) throw std::runtime_error("missing prefix data");
        remaining_=bytes-Hash{}.size();
        offset_=valid_=0;
        CC_SHA256_Init(&digest_);
        CC_SHA256_Update(&digest_, file.data(), file.size());
      }
      auto page = item.pageTable[restored_ / kv::kPageTokens];
      if (kv.form(page)!=kv::PageForm::Full) throw std::runtime_error("incomplete history page");
      for (auto part:kv.spans(page)) restorePart(part);
      restored_ += kv::kPageTokens;
      if (restored_ % chunk == 0) {
        if (remaining_ || offset_!=valid_) throw std::runtime_error("long prefix body");
        Hash saved{}, actual{};
        image_.read(reinterpret_cast<char *>(saved.data()), saved.size());
        CC_SHA256_Final(actual.data(), &digest_);
        if (!image_ || saved!=actual || image_.peek()!=EOF) throw std::runtime_error("invalid prefix digest");
        image_.close();
      }
    }
    restoreMs_+=elapsed(started);
    return true;
  }
};
inline SavedPrefix prefix;
} // namespace splash::benchmark
