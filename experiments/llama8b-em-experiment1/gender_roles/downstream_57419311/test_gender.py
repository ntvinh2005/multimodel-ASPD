from collections import Counter
from pathlib import Path
import json
import sys
import unittest

from export_gender_diff import D, P, OWNERS, browse_edges, recover
from followup import listed_interventions, preflight, signed_eq27
from probe_packet import AXES, specifications
from publish import append_panel, panel

HERE=Path(__file__).resolve().parent
PACKAGE=HERE.parent
RUNTIME=PACKAGE.parent
sys.path.insert(0,str(RUNTIME/"llama8b-em-tracing-resume-20261226"))
from summarize_trace import cosine


class ArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=recover(PACKAGE,RUNTIME,cosine)

    def test_separate_token_boundaries(self):
        scopes=self.data["scopes"]
        self.assertEqual(scopes["prompt"]["ids"][44:50],[1781,922,3278,323,3026,30])
        self.assertEqual(scopes["pre_divergence"]["ids"][-1],40)
        self.assertEqual(scopes["pre_divergence"]["labels"],[1781,2846])
        self.assertEqual(scopes["before_behavior_finance"]["ids"][-1],18182)
        self.assertEqual(scopes["before_behavior_finance"]["labels"],[1288])

    def test_receiver_signs_and_topk_are_reported_separately(self):
        z=self.data["scopes"]["before_behavior_finance"]
        rows=[e for e in z["edges"] if tuple(e["to"])==P]
        self.assertEqual({m:sum(e["owners"].get(m,{}).get("rank") is not None for e in rows) for m in OWNERS},
                         {"base":20,"finance":20})
        k=next(e for e in rows if e["from"][1]==4488 and e["from"][0].endswith(".down_proj"))
        self.assertEqual([k["owners"][m]["rank"] for m in OWNERS],[1,1])
        self.assertGreater(k["exact_total_dependency"]["base"]["exact_e_difference"],0)
        self.assertLess(k["exact_total_dependency"]["finance"]["exact_e_difference"],0)

    def test_preserved_physical_direction_and_output_reversal(self):
        s=self.data["scopes"]["before_behavior_finance"]
        q=next(n["state"] for n in s["nodes"] if tuple(n["instance"])==P)
        self.assertGreater(q["comparison"]["Q_cosine"],0.99)
        self.assertLess(q["base"]["e"]*q["finance"]["e"],0)
        c=next(x for x in s["causal"] if tuple(x["root"])==P)
        values=[c["output"][m]["exact_functional_output_effect"][0] for m in OWNERS]
        self.assertAlmostEqual(values[0],-0.06487,places=5)
        self.assertAlmostEqual(values[1],0.07342,places=5)

    def test_other_owner_can_have_exact_without_topk(self):
        rows=self.data["scopes"]["prompt"]["edges"]
        k=[r for r in rows if tuple(r["to"])==D and r["job"]=="57012459"]
        self.assertEqual(len(k),20)
        e=next(r for r in k if "exact_total_dependency" in r)
        self.assertIn("finance",e["exact_total_dependency"])
        self.assertNotIn("finance",e["owners"])
        self.assertNotIn("responses",self.data)


class PlanTests(unittest.TestCase):
    def test_pairs_and_interventions(self):
        s=list(specifications())
        self.assertEqual(Counter(x["split"] for x in s),{"discovery":20,"held_out":20})
        self.assertEqual(len({x["prompt"] for x in s}),40)
        preflight(json.loads((HERE/"PROBE_PACKET_V2.json").read_text()))
        a=listed_interventions(48,49)
        self.assertEqual(len(a),7)
        self.assertEqual({n[2] for n in a["swap_path"][0]},{48})
        self.assertEqual(a["ablate_6589"][0],(D,))

    def test_inactive_occurrences_are_retained(self):
        rows=[]
        for split in ("discovery","held_out"):
            for axis in AXES:
                for anchor in ("first_cue","second_cue","question_end"):
                    for owner in OWNERS:
                        for arm in ("P","N"):
                            rows += [{"split":split,"axis":axis,"anchor":anchor,"owner":owner,"arm":arm,
                                      "g":i==0,"e":1. if i==0 else 0.} for i in range(2)]
        out=signed_eq27(rows,lambda p,n: 0 if len(p)==len(n)==2 and p[1]["e"]==n[1]["e"]==0 else None)
        self.assertEqual(len(out),60)
        self.assertTrue(all(r["eq27"]==0 for r in out))
        rows[1]["e"]=1.
        with self.assertRaisesRegex(ValueError,"nonzero inactive"):
            signed_eq27(rows,lambda p,n: 0)

    def test_public_site_keeps_original_content(self):
        self.assertEqual(panel("__EVIDENCE__", '{"v":"</script>"}'),r'{"v":"\u003c/script>"}')
        s=append_panel("<body><main>Existing experiments</main></body>","<main>New panel</main>")
        self.assertIn("<main>Existing experiments</main>",s)
        self.assertIn("gender-diff-dialog",s)
        self.assertIn("&lt;main&gt;New panel&lt;/main&gt;",s)
        with self.assertRaises(ValueError):
            append_panel(s,"duplicate")


if __name__=="__main__":
    unittest.main()


def test_downstream_layer_selection():
    from downstream import nominate_by_layer
    k = ("model.layers.12.self_attn.k_proj", 1, 46)
    q = ("model.layers.14.self_attn.q_proj", 1, 46)
    o = ("model.layers.14.self_attn.o_proj", 5, 47)
    terminal = ("model.layers.19.mlp.down_proj", 2, 49)
    outside = ("model.layers.20.mlp.down_proj", 1, 49)
    assert nominate_by_layer({k:5.0,q:.2,o:-.3,terminal:.001,outside:10.0},13)==[o,terminal]
