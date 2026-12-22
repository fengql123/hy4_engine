#include "engine/DiskLabels.hpp"
#include "hy4/Checkpoint.hpp"
#include "remote/RemoteTier.hpp"
#include <iostream>
#include <thread>
#include <numeric>

using namespace splash;
using namespace splash::engine;
namespace fs=std::filesystem;
using File=model::SlotFile;

int main(int argc,char **argv) try {
    if (argc!=2) return 2;
    fs::path base(argv[1]);
    auto budget=std::make_shared<model::DiskBudget>(64ull<<20);
    auto file=[&](std::string name,size_t size,uint32_t label){
        auto f=std::make_shared<File>(File::slotBytesFor(size),budget,
            File::Persistence{base/(name+".slots"),base/(name+".records"),{std::byte{2}},label});
        f->finishAdoption();
        return f;
    };
    constexpr size_t bytes=1<<19;
    auto kvFile=file("kv",bytes,kvSlotLabelBytes(true));
    auto stateFile=file("state",sizeof(uint32_t),sizeof(StateLabel));
    std::vector<std::shared_ptr<File::Slot>> pages;
    constexpr uint32_t count=16;
    std::vector<uint32_t> data(bytes/4),buffer(data.size());
    for (uint32_t i=0;i<count;++i) {
        std::iota(data.begin(),data.end(),i);
        auto page=kvFile->acquire(bytes);
        auto write=kvFile->write(page,{std::as_bytes(std::span(data))},{});
        KvSlotLabel label;
        label.block.id=i+1;
        label.block.parent=i;
        label.block.lastUsed=i+1;
        std::iota(label.block.tokens.begin(),label.block.tokens.end(),1000+i*kv::kPageTokens);
        kvFile->label(page,encodeKvSlotLabel(label,true));
        if (!write->wait()) throw std::runtime_error("KV write");
        pages.push_back(page);
    }
    auto n=count*kv::kPageTokens;
    auto pending=splash::hy4::Boundary(n,stateFile).persist({});
    if (!pending || !pending->finish()) throw std::runtime_error("boundary write");
    auto disk=std::dynamic_pointer_cast<const splash::hy4::Boundary>(pending->state());
    disk->label(encodeLabel(StateLabel{count,count,n,0}));
    if (!kvFile->synchronize({})->wait() || !stateFile->synchronize({})->wait()) return 3;
    std::cout<<"READY"<<std::endl;
    std::string go;
    if (!std::getline(std::cin,go) || go!="READ") return 4;
    // Apply pressure only after the session is durable. Simulate another
    // conversation, leaving enough local space to recall the entire first.
    for (uint32_t i=0;i<count;++i) {
        auto page=kvFile->acquire(bytes);
        auto write=kvFile->write(page,{std::as_bytes(std::span(data))},{});
        KvSlotLabel label;
        label.block.id=i+1+count;
        label.block.parent=i?i+count:0;
        label.block.lastUsed=i+1+count;
        std::iota(label.block.tokens.begin(),label.block.tokens.end(),5000+i*kv::kPageTokens);
        kvFile->label(page,encodeKvSlotLabel(label,true));
        if (!write->wait()) throw std::runtime_error("pressure write");
        pages.push_back(page);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(800));
    auto ticket=disk->load({});
    if (!ticket || !ticket->finish()) throw std::runtime_error("boundary read");
    auto restored=ticket->snapshot();
    if (!restored || restored->bytes()!=disk->bytes() || restored->residentBytes()!=restored->bytes())
        throw std::runtime_error("state promotion changed logical size");
    for (uint32_t i=0;i<count;++i) {
        auto read=kvFile->read(pages[i],{std::as_writable_bytes(std::span(buffer))},{});
        std::iota(data.begin(),data.end(),i);
        if (!read->wait() || data!=buffer) throw std::runtime_error("KV read "+std::to_string(i));
    }
    std::cout<<"PASS KV bytes "<<count*bytes<<" boundary "<<n<<std::endl;
    kvFile->seal();stateFile->seal();
} catch(const std::exception &e) {
    std::cerr<<e.what()<<"\n";return 1;
}
