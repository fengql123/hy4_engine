#!/usr/bin/env python3
"""Remote-tier sidecar: the HF side of splash's RemoteTier (runtime/remote/RemoteTier.cpp).

Listens on a unix socket for the engine. Protocol (one line each):
  engine -> sidecar   UP <seq> <path>         upload a staged segment object
                      GET <seq> demand|pre    fetch a segment object
  sidecar -> engine   UPOK <seq> | UPFAIL <seq>
                      GETOK <seq> <path> | GETFAIL <seq>
Uploads are batched into commits (everything queued, up to --commit-max objects
per commit); downloads are plain HTTP GETs of the resolve URL, demand first.
Run with HF_TOKEN in the environment only (never on disk, never in the repository).
  sidecar.py serve --socket S --repo R --staging D --log L
  sidecar.py delete --repo R
"""
import argparse, asyncio, io, json, os, sys, threading, time
from pathlib import Path

# --lfs-gated: upload through the LFS protocol (httpx reads our file object),
# so uploads can stall while a fetch runs; must be set before the import.
if "--lfs-gated" in sys.argv:
    os.environ["HF_HUB_DISABLE_XET"] = "1"

import httpx
import numpy as np
import zstandard
from huggingface_hub import CommitOperationAdd, HfApi

TYPE = "dataset"


class Gate:
    """Fetches in progress hold uploads back: a saturated uplink delays the
    ACKs downloads need and queues their requests behind upload data."""

    def __init__(self):
        self.active = 0
        self.until = 0.0
        self.lock = threading.Lock()
        self.held_s = 0.0

    def busy(self):
        return self.active > 0 or time.monotonic() < self.until


class Bucket:
    """Aggregate rate cap shared by all streams (bytes/s); 0 = uncapped."""

    def __init__(self, rate):
        self.rate = rate
        self.t = time.monotonic()
        self.debt = 0.0

    async def take(self, n):
        if not self.rate:
            return
        now = time.monotonic()
        self.debt = max(0.0, self.debt - (now - self.t) * self.rate) + n
        self.t = now
        wait = self.debt / self.rate - 0.05
        if wait > 0:
            await asyncio.sleep(wait)


class GatedBytes(io.BytesIO):
    """Upload body that waits while the gate is busy, in small chunks."""

    def __init__(self, data, gate):
        super().__init__(data)
        self.gate = gate
        self.armed = False

    def read(self, n=-1):
        if self.armed:
            t = time.monotonic()
            while self.gate.busy():
                time.sleep(0.01)
            self.gate.held_s += time.monotonic() - t
            if n is None or n < 0 or n > 131072:
                n = 131072
        return super().read(n)


class Sidecar:
    def __init__(self, a):
        self.a = a
        self.api = None
        self.headers = {}
        if not a.emu:
            if not a.repo:
                raise SystemExit("the live store requires --repo")
            token = os.environ["HF_TOKEN"]
            self.api = HfApi(token=token)
            self.headers = {"Authorization": f"Bearer {token}"}
        self.log = open(a.log, "a")
        self.up_q: asyncio.Queue = asyncio.Queue()
        self.get_q: asyncio.PriorityQueue = asyncio.PriorityQueue()
        self.get_state = {}  # seq -> "queued-pre" | "queued-demand" | "active" | "done"
        self.writer = None
        self.order = 0
        self.uploading_bytes = 0
        self.gate = Gate()
        self.down = Bucket(self.a.down_mbs * 1e6)
        # Per-run key: objects are XORed with a keystream derived from it, so
        # a rerun of the same prompts uploads bytes HF has never seen (Xet
        # would otherwise deduplicate them against earlier runs and make
        # uploads look free).
        self.key = int.from_bytes(os.urandom(8), "little")

    def ev(self, **k):
        k["t"] = time.time()
        self.log.write(json.dumps(k) + "\n")
        self.log.flush()

    async def reply(self, line, peer):
        # A transfer can outlive the engine that queued it. The next engine
        # has its own outstanding segment IDs and must never see that ACK.
        if self.writer is not peer or peer.is_closing():
            return False
        try:
            peer.write((line + "\n").encode())
            await peer.drain()
            return True
        except ConnectionError:
            peer.close()
            return False

    def remote(self, seq):
        return f"seg/{int(seq):08d}.seg" + (".zst" if self.a.zstd else "")

    def scramble(self, seq, data):
        if not self.a.scramble:
            return data
        ks = np.random.Generator(np.random.PCG64([self.key, int(seq)])).bytes(len(data))
        return (np.frombuffer(data, np.uint8) ^ np.frombuffer(ks, np.uint8)).tobytes()

    def compress(self, seq, p):
        with open(p, "rb") as f:
            data = f.read()
        c = zstandard.ZstdCompressor(level=self.a.zstd, threads=2).compress(data) if self.a.zstd else data
        c = self.scramble(seq, c)
        return c, len(data), len(c)

    async def guarded(self, name, coro_fn, *args):
        while True:
            try:
                await coro_fn(*args)
            except Exception as e:  # noqa: BLE001
                import traceback
                self.ev(ev="task_error", task=name, error=repr(e)[:300], tb=traceback.format_exc()[-1500:])
                await asyncio.sleep(1)

    async def uploader(self):
        if self.a.emu:
            return await self.emu_uploader()
        while True:
            items = [await self.up_q.get()]
            while not self.up_q.empty() and len(items) < self.a.commit_max:
                items.append(self.up_q.get_nowait())
            raw = size = 0
            files = []
            for s_, p, _ in items:
                z, r, c = await asyncio.to_thread(self.compress, s_, p)
                files.append((s_, z)); raw += r; size += c
            if self.a.lfs_gated:
                ops = []
                for s_, p in files:
                    body = GatedBytes(p if isinstance(p, bytes) else open(p, "rb").read(), self.gate)
                    op = CommitOperationAdd(path_in_repo=self.remote(s_), path_or_fileobj=body)
                    body.armed = True
                    ops.append(op)
            else:
                ops = [CommitOperationAdd(path_in_repo=self.remote(s_), path_or_fileobj=p) for s_, p in files]
            t0 = time.perf_counter()
            ok = False
            for attempt in range(3):
                try:
                    await asyncio.to_thread(self.api.create_commit, self.a.repo, repo_type=TYPE, operations=ops,
                                            commit_message=f"segments {items[0][0]}..{items[-1][0]}")
                    ok = True
                    break
                except Exception as e:  # noqa: BLE001
                    self.ev(ev="commit_error", attempt=attempt, error=str(e)[:300])
                    await asyncio.sleep(2 + 4 * attempt)
            dt = time.perf_counter() - t0
            # Upload cap: the next commit waits until the bytes sent so far fit
            # the target rate, as on a link of that speed.
            if self.a.up_mbs and ok:
                pace = size / (self.a.up_mbs * 1e6) - dt
                if pace > 0:
                    await asyncio.sleep(pace)
                    dt += pace
            self.ev(ev="commit", ok=ok, objects=len(items), bytes=size, raw_bytes=raw, s=dt,
                    mb_s=size / dt / 1e6 if dt else 0)
            files = None
            for s, _, peer in items:
                await self.reply(f"{'UPOK' if ok else 'UPFAIL'} {s}", peer)

    async def emu_uploader(self):
        """Emulated remote: a link of --up-mbs carries each object, one after
        another, into --emu (a local directory standing in for the store)."""
        while True:
            seq, p, peer = await self.up_q.get()
            t0 = time.perf_counter()
            z, raw, size = await asyncio.to_thread(self.compress, seq, p)
            await asyncio.sleep(self.a.latency + size / (self.a.up_mbs * 1e6) if self.a.up_mbs else self.a.latency)
            with open(os.path.join(self.a.emu, self.remote(seq).replace("/", "_")), "wb") as f:
                f.write(z)
            dt = time.perf_counter() - t0
            self.ev(ev="commit", ok=True, objects=1, bytes=size, raw_bytes=raw, s=dt, mb_s=size / dt / 1e6)
            await self.reply(f"UPOK {seq}", peer)

    async def emu_get(self, seq):
        with open(os.path.join(self.a.emu, self.remote(seq).replace("/", "_")), "rb") as f:
            data = f.read()
        await asyncio.sleep(self.a.latency)
        # The link is shared by every stream: the bucket paces the bytes.
        for off in range(0, len(data), 1 << 20):
            await self.down.take(min(1 << 20, len(data) - off))
        return data

    async def downloader(self, client):
        while True:
            prio, order, seq, peer = await self.get_q.get()
            if peer is not self.writer:
                continue
            st = self.get_state.get(seq)
            if st in ("active", "done"):
                continue
            self.get_state[seq] = "active"
            self.gate.active += 1
            path = os.path.join(self.a.staging, f"down-{seq}-{order}.seg")
            t0 = time.perf_counter()
            ttfb = None
            n = 0
            ok = False
            for attempt in range(3):
                try:
                    if self.a.emu:
                        raw = await self.emu_get(seq)
                        ttfb = self.a.latency
                        def unpack_emu(b, seq=seq):
                            b = self.scramble(seq, b)
                            return zstandard.ZstdDecompressor().decompress(b) if self.a.zstd else b
                        data = await asyncio.to_thread(unpack_emu, raw)
                        n = len(raw)
                        with open(path, "wb") as f:
                            f.write(data)
                        ok = True
                        break
                    url = f"https://huggingface.co/datasets/{self.a.repo}/resolve/main/{self.remote(seq)}"
                    buf = bytearray()
                    async with client.stream("GET", url, headers=self.headers, follow_redirects=True) as r:
                        r.raise_for_status()
                        async for chunk in r.aiter_raw(1 << 20):
                            if ttfb is None:
                                ttfb = time.perf_counter() - t0
                            await self.down.take(len(chunk))
                            buf += chunk
                            n += len(chunk)
                    def unpack(b, seq=seq):
                        b = self.scramble(seq, b)
                        return zstandard.ZstdDecompressor().decompress(b) if self.a.zstd else b
                    data = await asyncio.to_thread(unpack, bytes(buf))
                    with open(path, "wb") as f:
                        f.write(data)
                    ok = True
                    break
                except Exception as e:  # noqa: BLE001
                    self.ev(ev="get_error", seq=seq, attempt=attempt, error=str(e)[:300])
                    n = 0
                    await asyncio.sleep(0.5)
            dt = time.perf_counter() - t0
            self.gate.active -= 1
            self.gate.until = time.monotonic() + self.a.gate_tail
            self.ev(ev="get", seq=seq, demand=prio == 0, ok=ok, bytes=n, s=dt, ttfb=ttfb,
                    mb_s=n / dt / 1e6 if dt else 0, upload_held_s=round(self.gate.held_s, 1))
            if peer is self.writer:
                self.get_state[seq] = "done"
            sent = await self.reply(f"GETOK {seq} {path}" if ok else f"GETFAIL {seq}", peer)
            if ok and not sent:
                Path(path).unlink(missing_ok=True)

    async def handle(self, reader, writer):
        if self.writer is not None and not self.writer.is_closing():
            writer.close()
            return
        self.writer = writer
        self.get_state.clear()
        self.ev(ev="engine_connected")
        try:
            await self.receive(reader, writer)
        except ConnectionError:
            pass
        finally:
            if self.writer is writer:
                self.writer = None
            writer.close()
            self.ev(ev="engine_closed")

    async def receive(self, reader, writer):
        while True:
            line = await reader.readline()
            if not line:
                return
            text = line.decode().rstrip("\n")
            parts = text.split(" ", 2)  # the path may contain spaces
            if not parts or not parts[0]:
                continue
            if parts[0] == "UP":
                self.up_q.put_nowait((parts[1], parts[2], writer))
            elif parts[0] == "GET":
                seq = parts[1]
                demand = len(parts) > 2 and parts[2].strip() == "demand"
                st = self.get_state.get(seq)
                if st in ("active",):
                    continue
                if st == "done":
                    self.get_state.pop(seq)  # a refetch after eviction
                    st = None
                if st == "queued-demand" or (st == "queued-pre" and not demand):
                    continue
                self.get_state[seq] = "queued-demand" if demand else "queued-pre"
                self.order += 1
                self.get_q.put_nowait((0 if demand else 1, self.order, seq, writer))

    async def hints(self, reader, writer):
        """Claude Code hints from the Splash server (one line each, e.g. "CCQ <root>"), passed on
        to the engine's tier over its own connection."""
        while True:
            line = await reader.readline()
            if not line:
                return
            text = line.decode().strip()
            if not text or not text.startswith("CC"):
                continue
            self.hint_count = getattr(self, "hint_count", 0) + 1
            if getattr(self, "writer", None) is not None:
                await self.reply(text, self.writer)

    async def main(self):
        if self.a.emu:
            os.makedirs(self.a.emu, exist_ok=True)
            self.ev(ev="emu", dir=self.a.emu, up_mbs=self.a.up_mbs, down_mbs=self.a.down_mbs, latency=self.a.latency)
        else:
            self.api.create_repo(self.a.repo, repo_type=TYPE, private=True, exist_ok=True)
            info = self.api.repo_info(self.a.repo, repo_type=TYPE)
            if not info.private:
                raise SystemExit("refusing: repo is not private")
            self.ev(ev="repo", repo=self.a.repo, private=info.private)
        Path(self.a.socket).unlink(missing_ok=True)
        lim = httpx.Limits(max_connections=32, max_keepalive_connections=32)
        async with httpx.AsyncClient(limits=lim, timeout=120) as client:
            tasks = [asyncio.create_task(self.guarded("uploader", self.uploader))]
            tasks += [asyncio.create_task(self.guarded("downloader", self.downloader, client))
                      for _ in range(self.a.download_streams)]
            server = await asyncio.start_unix_server(self.handle, path=self.a.socket)
            if self.a.hint_socket:
                Path(self.a.hint_socket).unlink(missing_ok=True)
                self.hint_server = await asyncio.start_unix_server(self.hints, path=self.a.hint_socket)
            print("sidecar ready", flush=True)
            try:
                async with server:
                    await server.serve_forever()
            finally:
                if self.a.hint_socket:
                    self.hint_server.close()
                if self.writer is not None:
                    self.writer.close()
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--socket", required=True)
    s.add_argument("--repo")
    s.add_argument("--staging", required=True)
    s.add_argument("--log", required=True)
    s.add_argument("--commit-max", type=int, default=16)
    s.add_argument("--download-streams", type=int, default=8)
    s.add_argument("--zstd", type=int, default=1, help="zstd level for objects, 0 = off")
    s.add_argument("--lfs-gated", action="store_true", help="LFS uploads that pause while fetches run")
    s.add_argument("--emu", default="", help="emulated remote: a local directory instead of the HF repo")
    s.add_argument("--latency", type=float, default=0.3, help="emulated remote request latency, s")
    s.add_argument("--up-mbs", type=float, default=0, help="emulated upload link, MB/s (0 = as is)")
    s.add_argument("--down-mbs", type=float, default=0, help="emulated download link, MB/s (0 = as is)")
    s.add_argument("--no-scramble", dest="scramble", action="store_false",
                   help="upload objects as is (reruns of the same prompts then deduplicate on HF)")
    s.add_argument("--gate-tail", type=float, default=0.5, help="seconds uploads stay paused after a fetch")
    s.add_argument("--hint-socket", default="", help="unix socket the Splash server sends Claude Code hints to")
    d = sub.add_parser("delete")
    d.add_argument("--repo", required=True)
    a = ap.parse_args()
    if a.cmd == "delete":
        api = HfApi(token=os.environ["HF_TOKEN"])
        if not a.repo.split("/")[-1].startswith("splash-tier-"):
            raise SystemExit("refusing to delete a repo not created by this benchmark")
        api.delete_repo(a.repo, repo_type=TYPE, missing_ok=True)
        print("deleted", a.repo)
        return
    asyncio.run(Sidecar(a).main())


if __name__ == "__main__":
    main()
