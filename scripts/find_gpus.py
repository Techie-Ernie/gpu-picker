#!/usr/bin/env python3
"""Rank cloud GPUs that are on offer right now for one training job.

Reads live offers from several clouds, drops the ones that break a constraint,
estimates run time and total cost, and ranks the rest. Read-only: it never rents
anything. Standard library only, and no API key is needed.

  find_gpus.py --workload asr --vram 20 --objective cost
  find_gpus.py --workload vit --vram 22 --ref-gpu "RTX 4090" --ref-hours 9 --deadline 6 --budget 25
"""
import argparse, gzip, json, math, os, re, sys, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
TIMEOUT = 15          # seconds per request
DEADLINE = 50         # seconds for all providers together
TRUST = {"low": 0, "medium": 1, "high": 2}
EU = set("AT BE BG HR CY CZ DE DK EE ES FI FR GR HU IE IT LT LU LV MT NL PL PT RO SE SI SK".split())
SHADEFORM_CLOUDS = {"lambdalabs": "lambda"}


# ---------------------------------------------------------------- GPU table

class Gpus:
    def __init__(self, path=DATA / "gpus.json"):
        d = json.loads(Path(path).read_text())
        self.gpus, self.workloads = d["gpus"], d["workloads"]
        self.scaling = {int(k): v for k, v in d["scaling"].items()}
        self.alias = {}
        for name, g in self.gpus.items():
            for a in {*g["aliases"], norm(name)}:
                self.alias.setdefault(a, []).append(name)

    def resolve(self, label, vram_gb=None):
        """Provider's label -> (our name, official VRAM). Modified cards give (name, None)."""
        names = self.alias.get(norm(label), [])
        if not names:
            return None
        if vram_gb is None:
            name = names[0]
            return name, self.gpus[name]["vram"][0]
        gap, name, vram = min((abs(v - vram_gb), n, v) for n in names for v in self.gpus[n]["vram"])
        return name, (vram if gap <= 0.12 * vram else None)

    def speed(self, name, workload):
        """(speed relative to one A100 80GB, measured?)"""
        g = self.gpus[name]
        if "speed" in g:
            mix = self.workloads[workload]
            logs = sum(w * math.log(g["speed"][k]) for k, w in mix.items())
            return math.exp(logs / sum(mix.values())), True
        base = self.gpus[g["like"]]
        ratio = math.sqrt(g["compute"] / base["compute"] * g["bw"] / base["bw"])
        return self.speed(g["like"], workload)[0] * ratio, False

    def scale(self, n):
        return n * self.scaling[max(k for k in self.scaling if k <= n)]


def norm(label):
    s = re.sub(r"nvidia|geforce|tesla|generation|intel cpu|amd cpu|with", "", label.lower())
    return re.sub(r"[^a-z0-9]", "", s)


# ---------------------------------------------------------------- fetching

def http(url, body=None, headers=None):
    req = urllib.request.Request(url, json.dumps(body).encode() if body is not None else None,
                                 {"Accept-Encoding": "gzip", "Content-Type": "application/json",
                                  "User-Agent": "gpu-picker/1.0", **(headers or {})})
    for attempt in (1, 2):
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                raw = r.read()
                return (gzip.decompress(raw) if r.headers.get("Content-Encoding") == "gzip" else raw).decode()
        except urllib.error.HTTPError as e:
            if attempt == 2 or e.code not in (429, 500, 502, 503, 504):
                raise RuntimeError(f"HTTP {e.code}") from None
        except (TimeoutError, OSError) as e:
            if attempt == 2:
                raise RuntimeError(f"no answer ({type(e).__name__})") from None
        time.sleep(1.5)


def offer(cloud, gpu, n, price, stock, **kw):
    """price = $/h for all n GPUs. stock: 'yes', 'low' or '?' (provider does not say)."""
    return {"cloud": cloud, "gpu_label": gpu, "n": n, "price": price, "stock": stock,
            "vram_raw": None, "vcpus": None, "country": None, "spot": False, "via": cloud,
            "ref": None, "notes": [], "boot_h": 0.0, "down_mbps": None, "down_cost_gb": 0.0,
            "max_hours": None, "reliability": None, "cuda": None, "kind": None, **kw}


def md_rows(text, heading):
    """Rows of the first Markdown table after a heading, as dicts."""
    m = re.search(rf"^#+ {re.escape(heading)}\s*$", text, re.M)
    if not m:
        raise RuntimeError(f"page layout changed: no '{heading}' section")
    rows = []
    for line in text[m.end():].splitlines():
        if line.startswith("|"):
            rows.append([c.strip() for c in line.strip().strip("|").split("|")])
        elif rows or line.startswith("#"):
            break
    if len(rows) < 3:
        raise RuntimeError(f"page layout changed: no table under '{heading}'")
    return [dict(zip(rows[0], r)) for r in rows[2:]]


def usd(s):
    m = re.search(r"\$([\d,]+(?:\.\d+)?)", s or "")
    return float(m.group(1).replace(",", "")) if m else None


def first(s):
    return int(re.search(r"\d+", s).group())


# Each source returns a list of offers, or raises RuntimeError with a plain reason.

def src_vast(a, gpus, get=http):
    """Without a key Vast.ai returns at most 64 offers, so ask for one GPU model at a time."""
    names = {"RTX 4500 Ada": "RTX 4500Ada", "RTX 4000 Ada": "RTX 4000Ada", "RTX 5000 Ada": "RTX 5000Ada",
             "RTX 6000 Ada": "RTX 6000Ada", "A100 40GB": ["A100 PCIE", "A100 SXM4"], "A100 80GB": "A100 SXM4", "A100 80GB PCIe": "A100 PCIE",
             "H100 PCIe": "H100 PCIE", "RTX PRO 6000": ["RTX PRO 6000 S", "RTX PRO 6000 WS"], "GH200": "GH200 SXM"}
    jobs = []
    if a.no_marketplace:
        return []
    for name, g in gpus.gpus.items():
        if usable(a, g, max(g["vram"])) and wanted(a, name):
            want = names.get(name, name)
            low = min(v for v in g["vram"] if v >= a.vram)
            for n in a.gpus:
                for kind in ["on-demand"] + (["bid"] if a.spot else []):
                    jobs.append((want if isinstance(want, list) else [want], low, n, kind))

    def one(job):
        labels, vram, n, kind = job
        q = {"type": kind, "limit": 12, "order": [["dph_total", "asc"]], "allocated_storage": a.disk,
             "gpu_name": {"in": labels}, "num_gpus": {"eq": n}, "gpu_ram": {"gte": int(vram * 1000 * 0.9)},
             "rentable": {"eq": True}, "verified": {"eq": True}, "disk_space": {"gte": a.disk},
             "reliability2": {"gte": a.min_reliability}, "cpu_cores_effective": {"gte": a.vcpus * n}}
        return json.loads(get("https://console.vast.ai/api/v0/bundles/", q))["offers"], kind

    out, errors = [], []
    with ThreadPoolExecutor(4) as ex:
        for f in [ex.submit(one, j) for j in jobs]:
            try:
                rows, kind = f.result()
            except RuntimeError as e:
                errors.append(str(e))
                continue
            for o in rows:
                geo = o.get("geolocation") or ""
                out.append(offer(
                    "vast", o["gpu_name"], o["num_gpus"], o["dph_total"], "yes", spot=kind == "bid",
                    vram_raw=o["gpu_ram"] / 1000, vcpus=o.get("cpu_cores_effective"),
                    country=geo.split(",")[-1].strip() or None, ref=f"offer {o['id']} (host {o.get('host_id')})",
                    cuda=o.get("cuda_max_good"),
                    down_mbps=o.get("inet_down"), down_cost_gb=o.get("inet_down_cost") or 0,
                    max_hours=(o.get("duration") or 0) / 3600 or None, reliability=o.get("reliability2"),
                    notes=["host can outbid or stop you"] if kind == "bid" else []))
    if errors and len(errors) == len(jobs):
        raise RuntimeError(errors[0])
    if errors:
        a.warnings.append(f"vast: {len(errors)} of {len(jobs)} lookups failed ({errors[0]}); some offers may be missing")
    return out


def src_runpod(a, gpus, get=http):
    key = os.environ.get("RUNPOD_API_KEY")
    out = []
    for n in a.gpus:
        for cloud, secure in (("runpod", True), ("runpod-community", False))[:1 if a.no_marketplace else 2]:
            if key:   # REST v2, the replacement for the GraphQL API
                url = (f"https://api.runpod.io/v2/catalog/gpus?include=AVAILABILITY&product=POD&count={n}"
                       f"&cloud={'SECURE' if secure else 'COMMUNITY'}&minVcpuCountPerGpu={a.vcpus}&minRamPerGpu={a.ram}")
                for g in json.loads(get(url, None, {"Authorization": f"Bearer {key}"}))["gpus"]:
                    level = g.get("availability") or "NONE"
                    price = g["price"].get("secure" if secure else "community")
                    if g["secure" if secure else "community"] and level != "NONE" and price:
                        out.append(offer(cloud, g["id"], n, price * n, "low" if level == "LOW" else "yes",
                                         vram_raw=g["memory"], ref=g["id"]))
                continue
            q = ("query($i:GpuLowestPriceInput){gpuTypes{id memoryInGb secureCloud communityCloud "
                 "lowestPrice(input:$i){stockStatus uninterruptablePrice}}}")
            d = json.loads(get("https://api.runpod.io/graphql",
                               {"query": q, "variables": {"i": {"gpuCount": n, "secureCloud": secure, "minVcpuCount": a.vcpus * n,
                                                                "minMemoryInGb": a.ram * n}}}))
            if not d.get("data"):
                raise RuntimeError("old GraphQL API no longer answers; set RUNPOD_API_KEY to use the new one")
            for g in d["data"]["gpuTypes"]:
                p = g["lowestPrice"] or {}
                # Prices are filled with a dummy value where the GPU is not sold in that cloud.
                if g["secureCloud" if secure else "communityCloud"] and p.get("stockStatus") and p.get("uninterruptablePrice"):
                    out.append(offer(cloud, g["id"], n, p["uninterruptablePrice"],
                                     "low" if p["stockStatus"] == "Low" else "yes", vram_raw=g["memoryInGb"], ref=g["id"]))
    for o in out:
        o["price"] += a.disk * 0.10 / 730
        o["vcpus"] = a.vcpus * o["n"]
    return out


def src_shadeform(a, gpus, get=http):
    out = []
    for t in json.loads(get("https://api.shadeform.ai/v1/instances/types"))["instance_types"]:
        c = t["configuration"]
        if c["gpu_manufacturer"] != "nvidia" or c["num_gpus"] not in a.gpus:
            continue
        label = c["gpu_type"]
        if label == "H100":
            label += "_sxm5" if "sxm" in c["interconnect"].lower() else "_pcie"
        elif label == "A100_80G" and "pcie" in c["interconnect"].lower():
            label += "_pcie"
        cloud = SHADEFORM_CLOUDS.get(t["cloud"], t["cloud"])
        for r in t["availability"]:
            spot = r["rental_type"] == "spot"
            if r["available"] and (a.spot or not spot):
                price = float(r["hourly_price"]) if r.get("hourly_price") else t["hourly_price"] / 100
                out.append(offer(cloud, label, c["num_gpus"], price, "yes", spot=spot, via="shadeform",
                                 vram_raw=c["vram_per_gpu_in_gb"], vcpus=c["vcpus"], country=r["display_name"][:2],
                                 ref=f"{t['shade_instance_type']} in {r['region']}",
                                 boot_h=t.get("boot_time", {}).get("max_boot_in_sec", 0) / 3600))
    return out


def src_nebius(a, gpus, get=http):
    out = []
    for r in md_rows(get("https://nebius.com/prices.md"), "NVIDIA GPU Instances"):
        price, item = usd(r["On-demand, GPU-hour"]), r["Item"]
        if not price:
            continue
        for n in {1, 8} & set(a.gpus) if "HGX" in item else {1} & set(a.gpus):
            out.append(offer("nebius", item, n, price * n, "?", vcpus=int(re.findall(r"\d+", r["vCPUs"])[-1]) * n,
                             notes=["from-price"] if "from" in r["On-demand, GPU-hour"] else []))
    if a.spot:
        for i in json.loads(get("https://api.nebius.cloud/billing/v1alpha1/spot-price"))["items"]:
            m = re.match(r"gpu-(h100|h200|b200|b300|rtx6000)", i["computeInstance"]["platform"])
            if m and i["price"]["unitTitle"] == "GPU hour":
                label = {"h100": "H100 SXM", "rtx6000": "RTX PRO 6000"}.get(m[1], m[1])
                for n in {1, 8} & set(a.gpus):
                    out.append(offer("nebius", label, n, float(i["price"]["value"]) * n, "?", spot=True, ref=i["region"],
                                     country={"us": "US", "uk": "GB", "me": "IL", "eu": "EU"}.get(i["region"][:2]),
                                     notes=["can be stopped at any time"]))
    return out


def src_modal(a, gpus, get=http):
    page = get("https://modal.com/pricing.md")
    extra = {r["Resource"]: usd(r["Per hour"]) for r in md_rows(page, "Functions")}
    side = a.vcpus / 2 * extra["CPU"] + a.ram * extra["Memory"]     # billed per physical core = 2 vCPUs
    out = []
    for r in md_rows(page, "GPU"):
        for n in a.gpus:
            if n <= 8:
                out.append(offer("modal", r["GPU"].replace(", ", " "), n, n * (usd(r["Per hour"]) + side), "?",
                                 vcpus=a.vcpus * n, max_hours=24, notes=["can be interrupted unless you pay 3x"]))
    return out


def src_beam(a, gpus, get=http):
    page = get("https://www.beam.cloud/pricing.md")
    out = []
    rate = {r["Resource"]: usd(r["Per hour"]) for r in md_rows(page, "CPU and memory") if "GPU" in r["Used for"]}
    if 1 in a.gpus:
        for r in md_rows(page, "GPU Tasks"):
            out.append(offer("beam", r["GPU"], 1, usd(r["Per hour"]) + a.vcpus * rate["CPU"] + a.ram * rate["RAM"],
                             "yes" if "instant" in r["Availability"].lower() else "?", vram_raw=first(r["VRAM"]),
                             vcpus=a.vcpus, notes=["needs the $20/month plan (includes $20 of use)"]))
    for r in md_rows(page, "On-demand"):    # whole machines; "last" prices are out of stock
        n = re.sub(r"\D", "", r["GPUs per machine"])
        if n and int(n) in a.gpus and r["Price per GPU"].startswith("from") and r["VRAM"]:
            spot = "spot" in r["Price per GPU"]
            if a.spot or not spot:
                out.append(offer("beam", r["GPU"], int(n), usd(r["Price per GPU"]) * int(n), "yes", spot=spot,
                                 vram_raw=first(r["VRAM"]), kind="unnamed", notes=["whole machine; underlying cloud not named"]))
    return out


def src_thunder(a, gpus, get=http):
    api = "https://api.thundercompute.com:8443"
    price = json.loads(get(f"{api}/pricing"))["pricing"]
    stock = json.loads(get(f"{api}/v2/status"))["specs"]
    out = []
    for key, s in json.loads(get(f"{api}/v2/specs"))["specs"].items():
        n, options = s["gpuCount"], sorted(s["vcpuOptions"])
        if n not in a.gpus or key not in price or stock.get(key) == "unavailable":
            continue
        vcpus = next((v for v in options if v >= a.vcpus * n), options[-1])
        cost = price[key] + (vcpus - options[0]) * price["additional_vcpus"] + max(0, a.disk - 100 * n) * price["disk_gb"]
        label = "H100 SXM" if key.startswith("h100") else re.sub(r"\(.*\)", "", s["displayName"])   # type per their pricing page
        out.append(offer("thunder", label, n, cost, "yes" if key in stock else "?",
                         vram_raw=s["vramGB"], vcpus=vcpus, country="US", ref=key))
    return out


SOURCES = {"vast": src_vast, "runpod": src_runpod, "shadeform": src_shadeform, "nebius": src_nebius,
           "modal": src_modal, "beam": src_beam, "thunder": src_thunder}


# ---------------------------------------------------------------- filtering and ranking

def torch_ok(have, need):
    v = lambda s: tuple(int(x) for x in re.findall(r"\d+", s)[:2])
    return not (have and need) or v(have) >= v(need)


def usable(a, g, vram):
    return vram >= a.vram and (g["bf16"] or not a.bf16) and torch_ok(a.torch, g.get("min_torch"))


def wanted(a, name):
    return (not a.only_gpu or any(norm(x) == norm(name) for x in a.only_gpu)) and \
        not any(norm(x) == norm(name) for x in a.exclude_gpu)


def reject(o, a, gpus, providers):
    """Fill in the estimates; return why the offer is unsuitable, or None."""
    hit = gpus.resolve(o["gpu_label"], o["vram_raw"])
    if hit is None:
        return "GPU not in the speed table"
    o["gpu"], o["vram"] = hit
    g, p = gpus.gpus[o["gpu"]], providers.get(o["cloud"])
    if p is None:
        p = {"trust": "low", "kind": "datacentre", "why": "not assessed", "url": ""}
    o.update(trust=p["trust"], trust_why=p["why"], kind=o["kind"] or p["kind"], url=p["url"])
    if o["vram"] is None:
        return "modified card (non-standard VRAM)"
    if not wanted(a, o["gpu"]):
        return "GPU excluded by you"
    if o["vram"] < a.vram:
        return "too little VRAM"
    if a.bf16 and not g["bf16"]:
        return "no BF16 support"
    if not torch_ok(a.torch, g.get("min_torch")):
        return f"needs PyTorch {g['min_torch']}+"
    if g.get("arm") and not a.arm:
        return "ARM CPU (allow with --arm)"
    if TRUST[o["trust"]] < TRUST[a.trust]:
        return f"provider trust below '{a.trust}'"
    if a.no_marketplace and o["kind"] in ("marketplace", "unnamed"):
        return "marketplace host" if o["kind"] == "marketplace" else "underlying cloud not named"
    if a.regulated and p.get("regulated") == "no":
        return "terms rule out regulated data"
    if a.in_stock and o["stock"] == "?":
        return "stock not confirmed"
    if a.region:
        if o["country"] is None:
            return "region unknown"
        if o["country"] not in a.region:
            return "wrong region"
    if o["vcpus"] is not None and o["vcpus"] < a.vcpus * o["n"]:
        return "too few vCPUs"
    if a.budget and p.get("min_spend", 0) > a.budget:
        return "minimum payment above the budget"
    if a.max_price and o["price"] > a.max_price:
        return "over the hourly price limit"

    one, o["measured"] = gpus.speed(o["gpu"], a.workload)
    o["speed"] = one * gpus.scale(o["n"])
    if g.get("note") and a.workload in g.get("note_for", [a.workload]):
        o["notes"].append(g["note"])
    o["per_unit"] = o["price"] / o["speed"]      # $ per A100-hour of work
    download = a.data_gb * 8000 / min(o["down_mbps"] or 1000, 1000, a.link_mbps or 1000) / 3600
    if not a.a100_hours and (a.budget or a.deadline):
        # Run time unknown: how much work fits inside the limits on this machine?
        fixed = download + a.setup_min / 60 + o["boot_h"]
        paid = (a.budget - a.data_gb * o["down_cost_gb"]) / o["price"] if a.budget else math.inf
        o["fits"] = (min(paid, a.deadline or math.inf, o["max_hours"] or math.inf) - fixed) * o["speed"]
        if o["fits"] <= 0:
            return "no time left after setup"
    if a.a100_hours:
        train = a.a100_hours / o["speed"] * (1 + (a.spot_overhead if o["spot"] else 0))
        o["train_h"] = train
        o["hours"] = train + download + a.setup_min / 60 + o["boot_h"]
        o["total"] = o["hours"] * o["price"] + a.data_gb * o["down_cost_gb"]
        if a.deadline and o["hours"] > a.deadline:
            return "misses the deadline"
        if a.budget and o["total"] > a.budget:
            return "over budget"
        if o["max_hours"] and o["hours"] > o["max_hours"]:
            if o["cloud"] != "modal":
                return "host leaves before the job ends"
            o["notes"].append("longer than Modal's 24 h limit: must resume from a checkpoint")
    return None


def score(o, a):
    """Lower is better."""
    timed = "total" in o
    cost, slow = (o["total"], o["hours"]) if timed else (o["per_unit"], 1 / o["speed"])
    return {"cost": cost, "speed": slow, "balanced": cost * slow}[a.objective]


def rank(offers, a, gpus, providers):
    kept, why = [], {}
    for o in offers:
        r = reject(o, a, gpus, providers)
        if r:
            why[r] = why.get(r, 0) + 1
        else:
            kept.append(o)
    kept.sort(key=lambda o: (round(score(o, a), 3), round(o["price"], 2), -(o["reliability"] or 0)))
    best, seen = [], set()
    for o in kept:      # one row per cloud + GPU + count
        k = (o["cloud"], o["gpu"], o["vram"], o["n"], o["spot"])
        if k not in seen:
            seen.add(k)
            best.append(o)
    return best, why


def collect(a, gpus):
    offers, failed = [], {}
    ex = ThreadPoolExecutor(len(a.providers))
    jobs = {p: ex.submit(SOURCES[p], a, gpus) for p in a.providers}
    end = time.time() + DEADLINE
    for p, f in jobs.items():
        try:
            offers += f.result(timeout=max(0.1, end - time.time()))
        except (TimeoutError, FutureTimeout):
            failed[p] = f"no answer within {DEADLINE}s"
        except RuntimeError as e:
            failed[p] = str(e)
        except Exception as e:      # a changed response format must not hide the other clouds
            failed[p] = f"unexpected reply ({type(e).__name__}: {e})"
    ex.shutdown(wait=False, cancel_futures=True)
    return offers, failed


# ---------------------------------------------------------------- output

def money(x):
    return f"${x:,.2f}"


def details(o):
    """What is known about the machine itself."""
    parts = [o["country"], f"{o['vcpus']:.0f} vCPU" if o["vcpus"] else None,
             f"host {o['reliability']:.1%}" if o["reliability"] else None,
             f"free for {o['max_hours'] / 24:.1f} days" if o["cloud"] == "vast" and o["max_hours"] else None,
             f"CUDA up to {o['cuda']:g}" if o["cuda"] else None]
    return ", ".join(p for p in parts if p)


def show(best, why, failed, a):
    timed = bool(a.a100_hours)
    limited = not timed and bool(a.budget or a.deadline)
    print(f"Live offers at {time.strftime('%Y-%m-%d %H:%M %Z')}. Best {a.objective}, workload '{a.workload}', "
          f"{a.vram:g}+ GB VRAM per GPU.\n")
    if best:
        head = ["#", "Cloud", "GPU", "VRAM", "$/h", "Speed"] + (["Hours", "Total"] if timed else ["$/A100-h"] + (["Fits up to"] if limited else [])) + ["Trust", "Stock", "Launch ref / notes"]
        rows = [head]
        for i, o in enumerate(best[:a.top], 1):
            via = f" (via {o['via']})" if o["via"] not in o["cloud"] else ""
            rows.append([str(i), o["cloud"] + via + (" SPOT" if o["spot"] else ""),
                         (f"{o['n']}x " if o["n"] > 1 else "") + o["gpu"], f"{o['vram']} GB", money(o["price"]),
                         f"{'' if o['measured'] else '~'}{o['speed']:.2f}"]
                        + ([f"{o['hours']:.1f}", money(o["total"])] if timed else [money(o["per_unit"])] + ([f"{o['fits']:.1f} A100-h"] if limited else []))
                        + [o["trust"], o["stock"], "; ".join(filter(None, [o["ref"], details(o), *o["notes"]]))])
        width = [max(len(r[c]) for r in rows) for c in range(len(head) - 1)]
        for r in rows:
            print("  ".join(v.ljust(w) for v, w in zip(r, width)) + "  " + r[-1])
        near = lambda o, k: abs(o[k] / best[0][k] - 1) <= 0.15
        cost_key, time_key = ("total", "hours") if timed else ("per_unit", "speed")
        need = {"cost": [cost_key], "speed": [time_key], "balanced": [cost_key, time_key]}[a.objective]
        tied = [o for o in best[1:a.top] if all(near(o, k) for k in need)]
        print("\nSpeed 1.00 = one A100 80GB. '~' = estimated from a similar GPU (usually within 15%, can be 40% off).")
        if any(o["stock"] == "low" for o in best[:a.top]):
            print("Stock 'low' often sells out before you launch. Have a second choice ready.")
        if tied:
            group = [best[0], *tied]
            other = (lambda o: o.get("total", o["price"])) if a.objective == "speed" else (lambda o: -o["speed"])
            rows = ", ".join(str(best.index(o) + 1) for o in group)
            print(f"Too close to call: rows {rows} are within 15% on {' and '.join(need).replace('per_unit', 'cost')}. "
                  f"The {'cheapest' if a.objective == 'speed' else 'fastest'} of them is row {best.index(min(group, key=other)) + 1}.")
    else:
        print("NOTHING FITS. The counts below show which limit to relax.")
    if why:
        print("Filtered out: " + ", ".join(f"{n} {r}" for r, n in sorted(why.items(), key=lambda x: -x[1])) + ".")
    for w in a.warnings:
        print("WARNING " + w)
    if a.regulated:
        print("REGULATED DATA: no cloud here is confirmed as suitable. Get its signed agreement (e.g. HIPAA BAA, GDPR DPA) before uploading.")
    for p, r in failed.items():
        print(f"NOT CHECKED {p}: {r}")
    if not timed:
        if limited and best:
            print("'Fits up to' = the most work each machine can do within your limits. The job fits if it would take one A100 80GB fewer hours than that.")
        print("No run time given, so no hours or totals, and Vast.ai end dates are shown but not checked"
              + (", and --data-gb only affects 'Fits up to'" if a.data_gb else "") + ". Add --ref-gpu and --ref-hours when known.")


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    f = p.add_argument
    f("--workload", required=True, choices=["vision", "vit", "asr", "tts", "llm", "diffusion", "other"],
      help="vision = CNNs and CNN detectors; vit = transformer vision models")
    f("--vram", type=float, required=True, help="GB needed on each GPU, headroom included")
    f("--objective", choices=["cost", "speed", "balanced"], default="balanced")
    f("--ref-gpu", help="GPU on which the run time is known")
    f("--ref-hours", type=float, help="hours the full job takes on one --ref-gpu")
    f("--budget", type=float, help="most to spend on the whole job, in $")
    f("--deadline", type=float, help="most hours from launch to finish")
    f("--max-price", type=float, help="most $/hour for the whole machine")
    f("--gpus", default="1", help="GPU counts to consider, e.g. 1,2,4")
    f("--data-gb", type=float, default=0, help="data to download to the machine")
    f("--link-mbps", type=float, help="your own upload speed, if the data comes from your computer")
    f("--disk", type=int, default=100, help="disk in GB")
    f("--vcpus", type=int, help="vCPUs per GPU (default 8, or 4 for llm)")
    f("--ram", type=int, default=32, help="system RAM per GPU in GB, for clouds that bill it")
    f("--torch", help="PyTorch version you are tied to, e.g. 2.5; hides GPUs it cannot use")
    f("--no-bf16", dest="bf16", action="store_false", help="allow GPUs without BF16")
    f("--arm", action="store_true", help="allow machines with ARM CPUs (GH200)")
    f("--trust", choices=list(TRUST), default="medium", help="lowest provider trust to accept")
    f("--no-marketplace", action="store_true", help="skip machines owned by third-party hosts or by an unnamed cloud")
    f("--regulated", action="store_true", help="health, financial or similar data: also implies --no-marketplace")
    f("--in-stock", action="store_true", help="only offers whose stock is confirmed")
    f("--spot", action="store_true", help="also show interruptible offers")
    f("--spot-overhead", type=float, default=0.15, help="extra time assumed for interruptions")
    f("--min-reliability", type=float, default=0.98, help="Vast.ai host score, 0 to 1")
    f("--region", help="country codes, e.g. US,CA or EU")
    f("--only-gpu", default="", help="comma-separated GPU names")
    f("--exclude-gpu", default="", help="comma-separated GPU names")
    f("--providers", default=",".join(SOURCES), help="comma-separated")
    f("--setup-min", type=float, default=15, help="minutes assumed for setting up")
    f("--top", type=int, default=10)
    f("--json", action="store_true")
    a = p.parse_args(argv)
    a.gpus = sorted({int(x) for x in a.gpus.split(",")})
    a.no_marketplace |= a.regulated
    a.vcpus = a.vcpus or (4 if a.workload == "llm" else 8)
    a.region = {c for r in (a.region or "").upper().split(",") if r for c in (EU | {"EU"} if r == "EU" else [r])}
    for k in ("only_gpu", "exclude_gpu", "providers"):
        setattr(a, k, [x.strip() for x in getattr(a, k).split(",") if x.strip()])
    if bad := set(a.providers) - set(SOURCES):
        p.error(f"unknown provider: {', '.join(sorted(bad))} (choose from {', '.join(SOURCES)})")
    if bool(a.ref_gpu) != bool(a.ref_hours):
        p.error("--ref-gpu and --ref-hours go together")
    a.warnings, a.a100_hours, a.error = [], None, p.error
    return a


def main(argv=None):
    a, gpus = parse(argv), Gpus()
    for name in a.only_gpu + a.exclude_gpu + ([a.ref_gpu] if a.ref_gpu else []):
        known = [name] if name in gpus.gpus else gpus.alias.get(norm(name), [])
        if len(known) != 1:
            a.error(f"'{name}' is ambiguous: use {' or '.join(known)}" if known else
                    f"unknown GPU '{name}'. Known: {', '.join(gpus.gpus)}")
    a.only_gpu = [gpus.resolve(x)[0] for x in a.only_gpu]
    a.exclude_gpu = [gpus.resolve(x)[0] for x in a.exclude_gpu]
    if a.ref_gpu:
        a.a100_hours = a.ref_hours * gpus.speed(gpus.resolve(a.ref_gpu)[0], a.workload)[0]
    offers, failed = collect(a, gpus)
    best, why = rank(offers, a, gpus, json.loads((DATA / "providers.json").read_text()))
    if a.json:
        print(json.dumps({"offers": best[:a.top], "filtered_out": why, "warnings": a.warnings, "not_checked": failed}, indent=1))
    else:
        show(best, why, failed, a)
    sys.stdout.flush()
    os._exit(0 if best else 3)      # do not wait for providers that never answered


if __name__ == "__main__":
    main()
