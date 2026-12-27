"""Offline tests: python3 -m unittest discover -s tests   (run from the skill folder)"""
import json, sys, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import find_gpus as F

GPUS = F.Gpus()
PROV = json.loads((F.DATA / "providers.json").read_text())
BASE = ["--workload", "vision", "--vram", "20"]


def args(*extra):
    a = F.parse(BASE + list(extra))
    if a.ref_gpu:
        a.a100_hours = a.ref_hours * GPUS.speed(a.ref_gpu, a.workload)[0]
    return a


def ranked(offers, *extra):
    return F.rank(offers, args(*extra), GPUS, PROV)


class GpuTable(unittest.TestCase):
    def test_provider_names_resolve(self):
        for label, vram, want in [
            ("NVIDIA GeForce RTX 4090", 24, "RTX 4090"), ("RTX 4090 PCIE", 24, "RTX 4090"),
            ("NVIDIA A100-SXM4-80GB", 80, "A100 80GB"), ("A100 PCIE", 40.96, "A100 40GB"), ("A100 SXM4", 81.92, "A100 80GB"),
            ("Nvidia A100 80 GB", None, "A100 80GB"), ("NVIDIA A100 80GB PCIe", 80, "A100 80GB PCIe"), ("A100 PCIE", 81.92, "A100 80GB PCIe"), ("A100_80G_pcie", 80, "A100 80GB PCIe"), ("NVIDIA H100 80GB HBM3", 80, "H100 SXM"), ("H100_nvl", 94, "H100 NVL"),
            ("NVIDIA HGX H200", None, "H200"), ("NVIDIA L40S with AMD CPU", None, "L40S"), ("H200", 143.77, "H200"),
            ("NVIDIA RTX PRO 6000 Blackwell Server Edition", 96, "RTX PRO 6000"), ("RTXPro6000", 96, "RTX PRO 6000"),
            ("RTX 6000Ada", 49.14, "RTX 6000 Ada"), ("L40S", 46.07, "L40S"), ("RTX PRO 5000", 73.4, "RTX PRO 5000")]:
            self.assertEqual(GPUS.resolve(label, vram)[0], want, label)

    def test_mig_slice_is_not_a_full_gpu(self):
        self.assertIsNone(GPUS.resolve("NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 1g.24gb", 24))

    def test_modified_card_is_dropped(self):
        best, why = ranked([F.offer("vast", "RTX 4090", 1, 0.3, "yes", vram_raw=49.14)])
        self.assertEqual((best, list(why)), ([], ["modified card (non-standard VRAM)"]))

    def test_every_estimate_has_a_measured_base(self):
        for name, g in GPUS.gpus.items():
            self.assertTrue("speed" in g or "speed" in GPUS.gpus[g["like"]], name)
            for w in GPUS.workloads:
                self.assertGreater(GPUS.speed(name, w)[0], 0)


class Ranking(unittest.TestCase):
    offers = staticmethod(lambda: [
        F.offer("vast", "RTX 4090", 1, 0.40, "yes", vram_raw=24.5, vcpus=16, country="US", max_hours=500),
        F.offer("runpod", "NVIDIA H100 80GB HBM3", 1, 4.00, "yes", vram_raw=80),
        F.offer("massedcompute", "L40S", 1, 0.10, "yes", vram_raw=48, vcpus=12, country="US"),
        F.offer("vast", "RTX 3090", 1, 0.20, "yes", vram_raw=24.5, vcpus=4)])

    def test_objectives(self):
        self.assertEqual(ranked(self.offers(), "--objective", "cost")[0][0]["gpu"], "RTX 4090")
        self.assertEqual(ranked(self.offers(), "--objective", "speed")[0][0]["gpu"], "H100 SXM")

    def test_filters_say_why(self):
        _, why = ranked(self.offers())
        self.assertEqual(why, {"provider trust below 'medium'": 1, "too few vCPUs": 1})
        self.assertIn("marketplace host", ranked(self.offers(), "--no-marketplace")[1])
        self.assertIn("region unknown", ranked(self.offers(), "--region", "US")[1])

    def test_unnamed_cloud_is_not_private(self):
        o = F.offer("beam", "A6000", 1, 0.5, "yes", vram_raw=48, kind="unnamed")
        self.assertEqual(ranked([o], "--no-marketplace")[1], {"underlying cloud not named": 1})
        self.assertEqual(len(ranked([dict(o, notes=[])])[0]), 1)

    def test_regulated_data(self):
        o = [F.offer("thunder", "L40", 1, 0.8, "yes", vram_raw=48), F.offer("vast", "RTX 4090", 1, 0.4, "yes", vram_raw=24)]
        self.assertEqual(ranked(o, "--regulated")[1], {"terms rule out regulated data": 1, "marketplace host": 1})

    def test_upload_from_a_slow_connection_is_counted(self):
        o = lambda *x: ranked(self.offers()[:1], "--ref-gpu", "RTX 4090", "--ref-hours", "5", "--data-gb", "45", *x)[0][0]["hours"]
        self.assertAlmostEqual(o("--link-mbps", "100") - o(), 0.9)

    def test_marketplaces_are_not_even_asked(self):
        self.assertEqual(F.src_vast(args("--no-marketplace"), GPUS, lambda *_: self.fail("asked Vast.ai")), [])

    def test_time_and_cost_arithmetic(self):
        o = ranked(self.offers()[:1], "--ref-gpu", "RTX 4090", "--ref-hours", "10", "--setup-min", "30")[0][0]
        self.assertAlmostEqual(o["hours"], 10.5)
        self.assertAlmostEqual(o["total"], 4.2)

    def test_budget_and_deadline(self):
        ref = ["--ref-gpu", "RTX 4090", "--ref-hours", "10"]
        self.assertEqual([o["gpu"] for o in ranked(self.offers(), *ref, "--deadline", "7")[0]], ["H100 SXM"])
        self.assertEqual([o["gpu"] for o in ranked(self.offers(), *ref, "--budget", "5")[0]], ["RTX 4090"])

    def test_host_must_outlive_the_job(self):
        o = F.offer("vast", "RTX 4090", 1, 0.4, "yes", vram_raw=24, vcpus=16, max_hours=5)
        self.assertIn("host leaves before the job ends", ranked([o], "--ref-gpu", "RTX 4090", "--ref-hours", "10")[1])

    def test_old_torch_hides_blackwell(self):
        o = F.offer("runpod", "NVIDIA GeForce RTX 5090", 1, 0.7, "yes", vram_raw=32)
        self.assertEqual(ranked([o], "--torch", "2.5")[1], {"needs PyTorch 2.7+": 1})
        self.assertEqual(len(ranked([dict(o, notes=[])], "--torch", "2.10")[0]), 1)


    def test_limits_without_a_run_time_give_break_even_work(self):
        o = ranked(self.offers()[:1], "--budget", "4", "--deadline", "8", "--setup-min", "60")[0][0]
        self.assertAlmostEqual(o["fits"], (8 - 1) * GPUS.speed("RTX 4090", "vision")[0])     # the deadline binds
        o = ranked(self.offers()[:1], "--budget", "2", "--deadline", "8", "--setup-min", "60")[0][0]
        self.assertAlmostEqual(o["fits"], (5 - 1) * GPUS.speed("RTX 4090", "vision")[0])     # the budget binds

    def test_minimum_payment_and_arm(self):
        o = [F.offer("nebius", "NVIDIA HGX H100", 1, 4.5, "?"), F.offer("lambda", "GH200", 1, 2.0, "yes", vram_raw=96)]
        self.assertEqual(ranked(o, "--budget", "15")[1], {"minimum payment above the budget": 1, "ARM CPU (allow with --arm)": 1})

    def test_reliable_host_wins_at_the_same_price(self):
        hosts = [F.offer("vast", "RTX 4090", 1, 0.4, "yes", vram_raw=24, vcpus=16, reliability=r) for r in (0.981, 0.999)]
        self.assertEqual(ranked(hosts)[0][0]["reliability"], 0.999)


class Sources(unittest.TestCase):
    def test_runpod_ignores_dummy_prices(self):
        g = {"id": "NVIDIA B200", "memoryInGb": 180, "secureCloud": True, "communityCloud": False,
             "lowestPrice": {"stockStatus": "High", "uninterruptablePrice": 0.5}}
        out = F.src_runpod(args(), GPUS, lambda *_: json.dumps({"data": {"gpuTypes": [g]}}))
        self.assertEqual([o["cloud"] for o in out], ["runpod"])

    def test_runpod_v2_uses_per_gpu_price(self):    # sample reply from Runpod's own API docs
        g = {"id": "NVIDIA GeForce RTX 4090", "name": "RTX 4090", "pool": "ADA_24", "manufacturer": "NVIDIA", "memory": 24,
             "secure": True, "community": True, "price": {"secure": 0.44, "community": 0.31}, "availability": "HIGH"}
        F.os.environ["RUNPOD_API_KEY"] = "test"
        try:
            out = F.src_runpod(args("--gpus", "2", "--disk", "0"), GPUS, lambda *_: json.dumps({"gpus": [g]}))
        finally:
            del F.os.environ["RUNPOD_API_KEY"]
        self.assertEqual([(o["cloud"], o["price"]) for o in out], [("runpod", 0.88), ("runpod-community", 0.62)])

    def test_serverless_price_includes_cpu_and_ram(self):
        page = ("### GPU Tasks\n\n| GPU | VRAM | Per hour | Availability |\n|--|--|--|--|\n| RTX 4090 PCIE | 24 GB | $0.69 | Start instantly |\n\n"
                "### CPU and memory\n\n| Resource | Used for | Per hour |\n|--|--|--|\n| CPU | Attached to a GPU | $0.18972 |\n| RAM | Attached to a GPU | $0.0198 |\n\n"
                "## On-demand\n\n| GPU | VRAM | GPUs per machine | Price per GPU |\n|--|--|--|--|\n| L40 | 48 GB |  | last $1.10/hr |\n| A40 | 48 GB | 1 | from $2.05/hr |\n")
        out = F.src_beam(args("--vcpus", "4", "--ram", "16"), GPUS, lambda *_: page)
        self.assertEqual([(o["gpu_label"], round(o["price"], 2)) for o in out], [("RTX 4090 PCIE", 1.77), ("A40", 2.05)])

    def test_thunder_stock_and_extra_vcpus(self):
        reply = {"pricing": {"pricing": {"l40_x1": 0.79, "h100_x1": 3.2, "additional_vcpus": 0.04, "disk_gb": 0.001}},
                 "v2/status": {"specs": {"l40_x1": "available", "h100_x1": "unavailable"}},
                 "v2/specs": {"specs": {k: {"displayName": f"NVIDIA {k[:-3].upper()} (48GB)", "vramGB": 48, "gpuCount": 1, "vcpuOptions": [6, 8, 12]}
                                        for k in ("l40_x1", "h100_x1")}}}
        out = F.src_thunder(args("--disk", "200"), GPUS, lambda url: json.dumps(reply[url.split(":8443/")[1]]))
        self.assertEqual([(o["gpu_label"].strip(), round(o["price"], 2), o["vcpus"]) for o in out], [("NVIDIA L40", 0.97, 8)])

    def test_changed_page_is_an_error_not_an_empty_list(self):
        with self.assertRaises(RuntimeError):
            F.src_modal(args(), GPUS, lambda *_: "# New layout")

    def test_one_broken_provider_does_not_hide_the_rest(self):
        a, old = args("--providers", "modal,thunder"), dict(F.SOURCES)
        F.SOURCES.update(modal=lambda *_: {}["x"], thunder=lambda *_: ["ok"])
        try:
            offers, failed = F.collect(a, GPUS)
        finally:
            F.SOURCES.update(old)
        self.assertEqual((offers, list(failed)), (["ok"], ["modal"]))


if __name__ == "__main__":
    unittest.main()
