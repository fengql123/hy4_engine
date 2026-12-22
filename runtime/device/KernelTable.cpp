#include "device/KernelTable.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace splash::metal {

KernelTable &KernelTable::instance() noexcept {
  static KernelTable table;
  return table;
}

KernelTable::KernelTable() {
  if (const char *v = std::getenv("HY4_KERNEL_SELECT"); v && *v) {
    const std::string_view s(v);
    if (s == "compiled") mode_ = false;
    else if (s != "measured") throw std::invalid_argument("HY4_KERNEL_SELECT must be compiled or measured");
  }
  // Check runs only: HY4_KERNEL_FORCE=trunk:N,router:N,expert:N,kvb:N forces a family's variant
  // code everywhere it applies (the seed elsewhere).
  if (const char *v = std::getenv("HY4_KERNEL_FORCE"); v && *v) {
    std::stringstream in(v);
    std::string item;
    while (std::getline(in, item, ',')) {
      const auto colon = item.find(':');
      if (colon == std::string::npos) throw std::invalid_argument("HY4_KERNEL_FORCE item without ':'");
      const std::string name = item.substr(0, colon);
      const auto code = int16_t(std::strtol(item.c_str() + colon + 1, nullptr, 0));
      const KernelFamily f = name == "trunk" ? KernelFamily::Trunk : name == "router" ? KernelFamily::Router
                             : name == "expert" ? KernelFamily::Expert : name == "kvb" ? KernelFamily::KvB
                             : throw std::invalid_argument("HY4_KERNEL_FORCE family " + name);
      force_[uint32_t(f)] = code;
      forced_ = forced_ || code != 0;
    }
  }
}

void KernelTable::set(uint64_t unit, uint32_t rows, int16_t variant) {
  if (rows > kMaxRows) return;
  for (auto &e : entries_)
    if (e.unit == unit) { e.variant[rows] = variant; return; }
  entries_.push_back({unit, {}});
  entries_.back().variant[rows] = variant;
}

uint32_t KernelTable::departures() const noexcept {
  uint32_t n = 0;
  for (const auto &e : entries_)
    for (auto v : e.variant) if (v) { ++n; break; }
  return n;
}

std::string KernelTable::digest() const {
  uint64_t h = 1469598103934665603ULL;
  auto mix = [&](uint64_t x) { for (int i = 0; i < 8; ++i) { h ^= uint8_t(x >> (8 * i)); h *= 1099511628211ULL; } };
  for (const auto &e : entries_) {
    bool any = false;
    for (auto v : e.variant) any = any || v;
    if (!any) continue;
    mix(e.unit);
    for (auto v : e.variant) mix(uint16_t(v));
  }
  char text[17];
  std::snprintf(text, sizeof text, "%016llx", (unsigned long long)h);
  return text;
}

bool KernelTable::load(const std::string &path, const std::string &fingerprint) {
  std::ifstream in(path);
  if (!in) return false;
  std::string tag, version, print;
  if (!(in >> tag >> version) || tag != "HY4KTABLE" || version != "1") return false;
  in.ignore(1);
  if (!std::getline(in, print) || print != fingerprint) return false;
  std::vector<Entry> read;
  std::string word;
  while (in >> word) {
    if (word == "END") { entries_ = std::move(read); return true; }
    Entry e{std::strtoull(word.c_str(), nullptr, 16), {}};
    for (auto &v : e.variant) {
      int x;
      if (!(in >> x)) return false;
      v = int16_t(x);
    }
    read.push_back(e);
  }
  return false;
}

bool KernelTable::save(const std::string &path, const std::string &fingerprint) const {
  const std::string temporary = path + ".tmp";
  {
    std::ofstream out(temporary);
    if (!out) return false;
    out << "HY4KTABLE 1\n" << fingerprint << "\n";
    for (const auto &e : entries_) {
      char unit[20];
      std::snprintf(unit, sizeof unit, "%016llx", (unsigned long long)e.unit);
      out << unit;
      for (auto v : e.variant) out << ' ' << v;
      out << "\n";
    }
    out << "END\n";
    if (!out) return false;
  }
  return std::rename(temporary.c_str(), path.c_str()) == 0;
}

} // namespace splash::metal
