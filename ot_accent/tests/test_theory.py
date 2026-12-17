"""The propositions of the paper, checked on a world where the truth is known."""
import numpy as np
import pytest

from otaccent import maps, metrics, variance
from otaccent.stats import centres, conditional_delta, global_delta, moments, profiles
from otaccent.synthetic import World


@pytest.fixture(scope="module")
def world():
    return World(n_accents=12, speakers_per_accent=8, seed=1)


@pytest.fixture(scope="module")
def table(world):
    return world.table(frames_per_cell=40)


def test_variance_components_are_recovered(world, table):
    est, var, shrink = variance.components(table), world.var, (world.K - 1) / world.K
    assert est["content"] == pytest.approx(var["content"] * shrink, rel=0.25)
    assert est["speaker"] == pytest.approx(var["speaker"], rel=0.15)
    assert est["accent (global)"] == pytest.approx(var["accent"], rel=0.35)
    assert est["accent x content"] == pytest.approx(var["accent_x_content"] * shrink, rel=0.15)
    assert est["speaker x content"] == pytest.approx(var["speaker_x_content"] * shrink, rel=0.15)
    assert est["residual"] == pytest.approx(var["residual"], rel=0.05)
    parts = sum(v for k, v in est.items() if k != "total")
    assert parts == pytest.approx(est["total"], rel=1e-9)


def test_no_accent_means_no_accent_component():
    tab = World(n_accents=12, speakers_per_accent=8, seed=2,
                var={"accent": 0.0, "accent_x_content": 0.0}).table()
    est = variance.components(tab)
    null = variance.permutation_null(tab, n_perm=100)
    for key in ("accent (global)", "accent x content"):
        lo, hi = np.quantile([n[key] for n in null], [0.005, 0.995])
        assert lo <= est[key] <= hi


def test_accent_component_exceeds_its_placebo(table):
    est, null = variance.components(table), variance.permutation_null(table, n_perm=100)
    assert est["accent x content"] > max(n["accent x content"] for n in null)


def test_conditional_delta_ignores_speaker_translations(table):
    """Proposition 1, last claim: x -> x + t_s changes the global delta, not the conditional one."""
    p, m = table.content(), table.means()
    t = np.random.default_rng(0).normal(size=(len(m), 1, m.shape[2]))
    src, tgt = table.idx("acc0"), table.idx("acc1")
    assert np.allclose(conditional_delta(m, p, src, tgt), conditional_delta(m + t, p, src, tgt))
    assert not np.allclose(global_delta(m, p, src, tgt), global_delta(m + t, p, src, tgt))


def test_delta_error_decays_as_one_over_S():
    """Proposition 1: error = (2/S) tr Sigma, with Sigma_u for global and Sigma_w for conditional."""
    world = World(n_accents=2, speakers_per_accent=64, seed=3)
    tab, shrink = world.table(frames_per_cell=200), (world.K - 1) / world.K
    noise = variance.sampling_noise(tab)
    for S in (1, 2, 4, 8, 16):
        e = variance.delta_error(tab, "acc0", "acc1", S, n_draws=300)
        assert e["global error"] == pytest.approx(2 / S * (world.var["speaker"] + noise["speaker"]), rel=0.2)
        assert e["conditional error"] == pytest.approx(
            2 / S * (world.var["speaker_x_content"] * shrink + noise["speaker x content"]), rel=0.2)
        assert e["conditional signal"] == pytest.approx(((world.v[1] - world.v[0]) ** 2).sum() / world.K, rel=0.2)


def test_translation_carries_the_voice_barycentre_replaces_it(world, table):
    """Proposition 3 on the frames of one source speaker moved from accent 0 to accent 1."""
    p, m = table.content(), table.means()
    src, tgt = table.idx("acc0"), table.idx("acc1")
    s = src[0]
    labels = np.tile(np.arange(world.K), 200)
    X = world.frames(s, labels)
    voice = lambda Y: metrics.profile(Y, labels, p)[0]     # personal profile, noise averaged out
    centre = lambda Y: np.array([Y[labels == k].mean(0) for k in range(world.K)]).mean(0)

    true_Delta = world.v[1] - world.v[0]
    Y = maps.shift(X, labels, Delta=true_Delta)
    assert np.allclose(centre(Y), centre(X), atol=1e-5)                    # speaker centre untouched
    assert np.allclose(voice(Y) - voice(X), true_Delta, atol=1e-4)         # only the accent term moved

    pool_labels = np.tile(np.arange(world.K), 100 * len(tgt))
    pool = np.concatenate([world.frames(t, np.tile(np.arange(world.K), 100)) for t in tgt])
    Z = maps.barycentre(X, labels, pool, pool_labels, k=8)
    # the source centre is replaced by a convex combination of target speakers' centres:
    # it travels most of the way to their mean (nearest neighbours favour the closest of them)
    target_centre = (world.u[tgt] + world.m[1]).mean(0) + world.mu.mean(0)
    assert np.linalg.norm(centre(Z) - target_centre) < 0.5 * np.linalg.norm(centre(X) - target_centre)
    assert Z.var(0).sum() < pool.var(0).sum()                              # Cov T(X) below Cov Y


def test_shifted_speaker_is_identified_as_target_accent(world, table):
    p, m = table.content(), table.means()
    names = np.unique(table.accents)
    src, tgt = table.idx("acc0", exclude=["spk000"]), table.idx("acc1")
    Delta = conditional_delta(m, p, src, tgt)                              # fitted without speaker 0
    labels = np.tile(np.arange(world.K), 100)
    X = world.frames(0, labels)
    refs = np.stack([profiles(m, p)[table.idx(a, exclude=["spk000"])].mean(0) for a in names])
    score = lambda Y: accent_scores_of(Y, labels, refs, p)
    assert names[score(X).argmax()] == "acc0"
    assert names[score(maps.shift(X, labels, Delta=Delta)).argmax()] == "acc1"
    assert score(maps.shift(X, labels, Delta=Delta, lam=0.5))[1] < score(maps.shift(X, labels, Delta=Delta))[1]


def accent_scores_of(Y, labels, refs, p):
    prof, present = metrics.profile(Y, labels, p)
    return metrics.accent_scores(prof, present, refs, p)


def test_editors_are_identity_at_zero_strength_and_spare_silence(world, table):
    p = table.content()
    labels = np.r_[np.full(10, -1), np.tile(np.arange(world.K), 5)]
    X = world.frames(0, labels)
    src, tgt = table.idx("acc0"), table.idx("acc1")
    Delta, delta = conditional_delta(table.means(), p, src, tgt), global_delta(table.means(), p, src, tgt)
    mom = lambda i: moments(table, i, p)
    edits = [maps.shift(X, labels, Delta, delta, lam=1, kappa=1),
             maps.affine(X, labels, mom(src), mom(tgt), centre=centres(table.means(), p)[0]),
             maps.barycentre(X, labels, X[::-1].copy(), labels[::-1].copy())]
    for Y in edits:
        assert np.array_equal(Y[:10], X[:10])
        assert not np.allclose(Y[10:], X[10:])
    assert np.allclose(maps.shift(X, labels, Delta, delta, lam=0, kappa=0), X)
    assert np.allclose(maps.affine(X, labels, mom(src), mom(tgt), lam=0), X)


def test_loso_accent_identification_prefers_the_conditional_view():
    """With a large speaker variance and few speakers, the centre is a poor accent cue; the profile is not."""
    tab = World(n_accents=6, speakers_per_accent=4, seed=4, var={"speaker": 6.0}).table()
    acc = metrics.loso_accent_id(tab)
    assert acc["conditional"] > 0.9 > acc["global"]


# ---- plumbing that the paper depends on ----------------------------------------

def test_pace_reimplementation_is_identity_at_zero_and_moves_otherwise(world):
    from otaccent import pace
    labels = np.tile(np.arange(world.K), 10)
    X = np.concatenate([world.frames(s, labels) for s in range(16)])
    accents = np.repeat(world.accent_of[:16], len(labels))
    sub = pace.fit_subspace(X, accents, dim=8)
    assert np.allclose(sub[2] @ sub[2].T, np.eye(8), atol=1e-4)
    src, bank = world.frames(0, labels), X[accents == 1]
    assert np.allclose(pace.edit(src, bank, sub, alpha=0, gamma=0), src, atol=1e-4)
    moved = pace.edit(src, bank, sub, alpha=1, gamma=0.7)
    assert np.isfinite(moved).all() and not np.allclose(moved, src, atol=1e-2)


def test_bootstrap_resamples_speakers_not_items():
    from experiments.paper_assets import bootstrap
    values = np.r_[np.zeros(50), np.ones(50)]
    by_item = bootstrap(values, np.arange(100))
    by_speaker = bootstrap(values, np.r_[np.zeros(50), np.ones(50)])
    assert by_item[0] == by_speaker[0] == 0.5
    assert (by_speaker[2] - by_speaker[1]) > 2 * (by_item[2] - by_item[1])     # two speakers: a wide interval


def test_two_way_bootstrap_counts_the_reference_speaker():
    """Items whose value depends on the reference speaker: resampling only sources is overconfident."""
    from experiments.paper_assets import bootstrap
    rng = np.random.default_rng(0)
    speakers = [f"s{i}" for i in range(8)]
    effect = dict(zip(speakers, rng.normal(0, 1, 8)))                  # each person shifts the score as a reference
    src, ref = zip(*[(a, b) for a in speakers for b in speakers if a != b])
    values = [effect[b] + rng.normal(0, 0.05) for b in ref]
    one = bootstrap(values, src)
    two = bootstrap(values, src, ref)
    assert one[0] == two[0]
    assert (two[2] - two[1]) > 3 * (one[2] - one[1])
    plain = bootstrap(values, src)                                      # refs=None is the old behaviour
    assert plain == one


def test_axis_position_and_margin():
    p = np.full(3, 1 / 3)
    a, b = np.zeros((3, 2)), np.ones((3, 2))
    present = np.ones(3, bool)
    for t in (-1.0, 0.0, 0.5, 1.0):
        assert np.isclose(metrics.axis_position(a + t * (b - a), present, a, b, p), t)
    assert np.isclose(metrics.accent_margin(np.array([0.9, 0.1, 0.3]), 0), 0.7)


def test_annotation_labels_are_parsed():
    from otaccent.corpus import parse_annotated, PHONE_ID
    assert parse_annotated("AH0") == (PHONE_ID["AH"], "AH", "ok")
    assert parse_annotated("sil") == (-1, "", "silence")
    assert parse_annotated("DH,D,s") == (PHONE_ID["DH"], "D", "s")
    assert parse_annotated(" T , sil , d ") == (PHONE_ID["T"], "SIL", "d")
    assert parse_annotated("sil,AH,a") == (-1, "AH", "a")
    assert parse_annotated("Z,S*,s") == (PHONE_ID["Z"], "S*", "s")


def test_alignment_override_reads_one_aligner_for_both_corpora(tmp_path):
    from otaccent import corpus
    l2, cmu, mfa = tmp_path / "l2", tmp_path / "cmu", tmp_path / "mfa"
    (l2 / "ABA" / "wav").mkdir(parents=True)
    (l2 / "ABA" / "wav" / "arctic_a0001.wav").touch()
    (cmu / "cmu_us_bdl_arctic" / "wav").mkdir(parents=True)
    (cmu / "cmu_us_bdl_arctic" / "wav" / "arctic_a0001.wav").touch()
    (cmu / "cmu_us_bdl_arctic" / "etc").mkdir()
    (cmu / "cmu_us_bdl_arctic" / "etc" / "txt.done.data").write_text('( arctic_a0001 "Author of the danger trail." )\n')
    assert corpus.utterances(l2, cmu, mfa) == []                         # nothing aligned yet: nothing found
    for spk in ("ABA", "bdl"):
        (mfa / spk).mkdir(parents=True)
        (mfa / spk / "arctic_a0001.TextGrid").touch()
    found = {u.speaker: u for u in corpus.utterances(l2, cmu, mfa)}
    assert set(found) == {"ABA", "bdl"} and all(u.align.parent.parent == mfa for u in found.values())
    assert found["bdl"].text() == "Author of the danger trail."


def test_matched_placebo_has_the_effort_of_the_shift(world, table):
    from experiments.e2_maps import build_systems
    p = table.content()
    a0, a1 = table.idx(table.accents[0]), table.idx(table.accents[8])
    src, tgt = a0[:3], a1[:3]
    pool = (np.zeros((4, table.sx.shape[-1])), np.zeros(4, int), np.zeros((4, table.sx.shape[-1])))
    systems = build_systems(table, p, a0[3], src, tgt, pool, 4, None, None)
    labels = np.tile(np.flatnonzero(p > 0), 20)
    X = world.frames(int(a0[3]), labels)
    effort = lambda name: ((systems[name](X, labels, 1.0) - X) ** 2).sum(1).mean()
    assert np.isclose(effort("placebo, matched"), effort("conditional shift"), rtol=0.05)


def test_paper_build_fills_known_numbers_and_flags_missing_ones(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("build", "paper/build.py")
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    (tmp_path / "t.md").write_text("| a |\n|---|\n| 1 |\n")
    text, missing = build.fill("x={{a.b|.2f}} n={{n}} y={{c}} {{table:t}} {{table:none}}",
                               {"a.b": 0.12345, "n": 7, "c": None}, tmp_path)
    assert "x=0.12 n=7" in text and "| 1 |" in text
    assert missing == ["c", "table:none"] and "**[TBD: c]**" in text


def test_accent_pairs():
    from types import SimpleNamespace
    from experiments.common import accent_pairs
    names = ["a", "b", "c"]
    assert len(accent_pairs(SimpleNamespace(pairs="all"), names)) == 6
    assert accent_pairs(SimpleNamespace(pairs="same"), names) == [("a", "a"), ("b", "b"), ("c", "c")]
    assert accent_pairs(SimpleNamespace(pairs=[["a", "c"]]), names) == [("a", "c")]


def test_e2_runs_end_to_end_and_names_its_files_by_tag(tmp_path):
    """The whole E2 script on the synthetic world, same-accent pairs: every output file carries the tag."""
    import os, subprocess, sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    run = lambda *args: subprocess.run([sys.executable, "-m", *args, "--config", str(root / "config.yaml"), "--synthetic"],
                                       cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(root)}, check=True,
                                       capture_output=True)
    run("experiments.e2_maps", "--folds", "test", "--set", "tag=t", "--set", "pairs=same", "--set", "strengths=[1.0]",
        "--set", 'systems=["placebo", "global barycentre"]')
    out = tmp_path / "results_synthetic"
    assert {p.name for p in out.iterdir()} == {"e2_maps_t.csv", "e2_maps_t_summary.csv", "e2_maps_t_frontier.pdf",
                                               "e2_maps_t.meta.json"}
    rows = [line.split(",") for line in (out / "e2_maps_t.csv").read_text().splitlines()]
    head, rows = rows[0], rows[1:]
    assert all(r[head.index("source")] == r[head.index("target")] for r in rows)       # --set wins over the synthetic default
    assert {r[head.index("fold")] for r in rows} == {"1", "2", "3"}                    # test folds only
    # retrieval from other speakers of the same accent: the voice moves, the placebo translation leaves it
    mean = lambda system, k: np.mean([float(r[head.index(k)]) for r in rows if r[head.index("system")] == system])
    assert mean("global barycentre", "centre_shift") > 10 * mean("placebo", "centre_shift")


def test_exam_texts_show_values_when_they_exist_and_honest_blanks_when_they_do_not():
    """english/build.py: table cells, intervals, ranges and figures never invent content."""
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("english_build", Path(__file__).resolve().parents[1] / "english" / "build.py")
    eb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eb)
    numbers = {"a": 1.234, "a.lo": 1.0, "a.hi": 1.5, "r_lo": 0.1, "r_hi": 0.2, "n": None}
    src = "|{{cell:a|.1f}}|{{cellci:a|+.2f}}|{{cellrange:r|.1f}}|{{cell:missing}}|{{cellci:n}}|{{cellrange:none}}|"
    assert eb.prepare(src, numbers) == "|1.2|+1.23 [+1.00, +1.50]|0.1 to 0.2||||"
    box = eb.prepare("{{figure:no_such_figure|what it will show}}", numbers)
    assert "placeholder for a figure" in box and "what it will show" in box and "includegraphics" not in box


def test_prepare_mfa_lays_out_both_corpora(tmp_path):
    from experiments.prepare_mfa import sources
    (tmp_path / "l2" / "ABA" / "wav").mkdir(parents=True)
    (tmp_path / "l2" / "ABA" / "transcript").mkdir()
    (tmp_path / "l2" / "ABA" / "wav" / "arctic_a0001.wav").touch()
    (tmp_path / "l2" / "ABA" / "transcript" / "arctic_a0001.txt").write_text("Author of the danger trail.\n")
    for spk in ("bdl", "ksp"):
        d = tmp_path / "cmu" / f"cmu_us_{spk}_arctic"
        (d / "wav").mkdir(parents=True), (d / "etc").mkdir()
        (d / "wav" / "arctic_a0001.wav").touch()
        (d / "etc" / "txt.done.data").write_text('( arctic_a0001 "Author of the danger trail." )\n')
    found = {(s, t) for s, _, t in sources(tmp_path / "l2", tmp_path / "cmu")}
    assert found == {(s, "Author of the danger trail.") for s in ("ABA", "bdl", "ksp")}


def test_audio_store_keeps_every_clip_once_with_a_manifest(tmp_path):
    import csv
    import soundfile as sf
    from experiments.e2_maps import AudioStore
    store = AudioStore(tmp_path / "e2_maps_audio")
    wavs = [np.sin(np.linspace(0, 50, 1600)) * 0.5, np.full(800, 2.0)]   # the second is clipped to 1
    args = (1, "hindi", "RRBI")
    store.save(*args, None, "identity", 0.0, ["arctic_b0530", "arctic_b0531"], ["a", "b"], wavs, 16000)
    store.save(*args, "korean", "conditional + global shift", 1.5, ["arctic_b0530", "arctic_b0531"], ["a", "b"],
               wavs, 16000)
    store.save(*args, "korean", "conditional + global shift", 1.5, ["arctic_b0530", "arctic_b0531"], ["a", "b"],
               wavs, 16000)                                                    # a resumed run: no new rows
    rows = list(csv.DictReader(open(store.manifest)))
    assert len(rows) == 4
    edit = [r for r in rows if r["system"] != "identity"][0]
    assert edit["path"] == "fold1/RRBI/korean/conditional_plus_global_shift/s1.5/arctic_b0530.flac"
    assert [r["path"] for r in rows if r["system"] == "identity"][0] == "fold1/RRBI/identity/arctic_b0530.flac"
    back, sr = sf.read(store.root / edit["path"])
    assert sr == 16000 and len(back) == 1600 and np.abs(back - wavs[0]).max() < 1e-3
    assert np.allclose(sf.read(store.root / rows[1]["path"])[0], 1.0, atol=1e-3)


# ---- journal A9: sex is balanced inside every accent, and nothing may unbalance it -----------------

def sex_world(seed, speakers_per_accent=4, n_accents=6, **var):
    v = {"accent": 0.0, "accent_x_content": 0.0, "sex": 2.0, "sex_x_content": 4.0} | var
    world = World(n_accents=n_accents, speakers_per_accent=speakers_per_accent, n_phones=20, dim=32, seed=seed, var=v)
    return world, np.where(world.sex_of == 0, "M", "F")


def test_folds_hold_out_one_sex_and_every_accent_is_balanced():
    from otaccent import corpus
    groups = [*corpus.L2_ARCTIC.values(), *corpus.CMU_ARCTIC.values()]
    for f in range(4):
        assert len({corpus.SEX[g[f]] for g in groups}) == 1, f"fold {f}"
    for g in groups:
        assert sorted(corpus.SEX[s] for s in g) == ["F", "F", "M", "M"]
    l2 = [s for g in corpus.L2_ARCTIC.values() for s in g]
    assert len(l2) == len(set(l2)) == 24 and sum(corpus.SEX[s] == "M" for s in l2) == 12
    assert sorted(["xyz", "TNI", "ASI", "SVBI"], key=corpus.fold_key) == ["ASI", "SVBI", "TNI", "xyz"]
    assert corpus.sexes(["ABA", "slt"]).tolist() == ["M", "F"] and corpus.sexes(["ABA", "spk000"]) is None


def test_free_placebo_is_biased_by_a_balanced_trait_and_the_stratified_one_is_not():
    # no accent x phone at all; a sex x phone term, balanced inside each accent as in L2-ARCTIC
    world, sex = sex_world(seed=11)
    tab = world.table()
    est = variance.components(tab)["accent x content"]
    free = [n["accent x content"] for n in variance.permutation_null(tab, n_perm=200, seed=0)]
    within = [n["accent x content"] for n in variance.permutation_null(tab, n_perm=200, seed=0, strata=sex)]
    lo, hi = np.quantile(within, [0.025, 0.975])
    assert lo <= est <= hi                                    # the honest placebo: no accent, no claim
    assert est < np.quantile(free, 0.025)                     # the free one would hide a real effect
    assert np.mean(within) < np.mean(free) - 0.3


def test_stratified_delta_error_follows_the_within_sex_prediction():
    from otaccent.stats import remove_group_means
    world, sex = sex_world(seed=12, speakers_per_accent=16, n_accents=2, accent_x_content=0.5)
    tab = world.table()
    within = remove_group_means(tab, sex)
    comp, noise = variance.components(within), variance.sampling_noise(within)
    predicted = 2 / 2 * (comp["speaker x content"] + noise["speaker x content"])
    strat = variance.delta_error(tab, "acc0", "acc1", 2, n_draws=400, seed=0, strata=sex)["conditional error"]
    free = variance.delta_error(tab, "acc0", "acc1", 2, n_draws=400, seed=0)["conditional error"]
    assert abs(strat / predicted - 1) < 0.25
    assert free > 1.5 * strat                                 # unmatched sets carry the sex term


def test_removing_group_means_is_an_exact_translation_of_each_cell():
    from otaccent.stats import remove_group_means
    world, sex = sex_world(seed=13)
    tab = world.table(frames_per_cell=10)
    out = remove_group_means(tab, sex)
    var = lambda t: t.sxx / t.n[..., None] - (t.sx / t.n[..., None]) ** 2
    assert np.allclose(var(out), var(tab), atol=1e-6)                     # within-cell spread unchanged
    m = out.means()
    assert np.allclose(m[sex == "M"].mean(0), m[sex == "F"].mean(0), atol=1e-6)


def test_placebo_pair_is_one_against_one_of_the_same_sex():
    from experiments.e2_maps import placebo_pair
    strata = np.array(["M", "F", "M", "F", "F"])
    assert placebo_pair(np.array([1, 2, 3]), strata) == ([1], [3])
    assert placebo_pair(np.array([1, 2, 3])) == ([1], [2, 3])              # A3, without sexes


def test_loso_identification_is_not_handicapped_by_sex_with_strata():
    world, sex = sex_world(seed=14, accent_x_content=1.0)
    tab = world.table()
    plain, strat = metrics.loso_accent_id(tab), metrics.loso_accent_id(tab, strata=sex)
    # no global accent term in this world: chance is 1/6. Without strata the left-out speaker's own
    # accent is the one short of their sex, and the centre is pushed below chance
    assert plain["global"] < 1 / 6 - 0.05 and abs(strat["global"] - 1 / 6) < 0.1
    assert strat["conditional"] >= plain["conditional"]


# ---- journal A10 and A12: measures from saved audio ------------------------------------------------

def test_phone_strings_are_decoded_mapped_and_aligned():
    from otaccent.corpus import PHONES
    P = lambda s: [PHONES.index(x) for x in s.split()]
    assert metrics.ctc_greedy([0, 3, 3, 0, 3, 5, 5, 0], blank=0) == [3, 3, 5]
    ids, unknown = metrics.ipa_to_arpa(["ð", "ə", "k", "æ", "t", "a", "ɪ", "iː", "n̩", "ʔ", "ˈ"])
    assert ids == P("DH AH K AE T AY IY N") and unknown == 1          # the glottal stop has no phone
    assert metrics.canonical_phones(np.array([-1, 4, 4, 7, -1, 7, 7])) == [4, 7, 7]
    pairs = metrics.align_phones(P("DH AH K AE T"), P("D AH K T"))
    assert pairs == [(P("DH")[0], P("D")[0]), *[(c, c) for c in P("AH K")], (P("AE")[0], metrics.DELETION),
                     (P("T")[0], P("T")[0])]
    entries = [(0, 1, PHONES.index("TH"), "T", "s"), (1, 2, PHONES.index("AH"), "AH", "ok"),
               (2, 3, PHONES.index("D"), "SIL", "d"), (3, 4, -1, "AH", "a"), (4, 5, PHONES.index("Z"), "S*", "s")]
    assert metrics.annotation_pairs(entries) == [(PHONES.index("TH"), PHONES.index("T")), (PHONES.index("AH"),) * 2,
                                                 (PHONES.index("D"), metrics.DELETION), (PHONES.index("Z"), PHONES.index("S"))]


def test_confusion_profiles_name_the_accent_whose_errors_they_share():
    # six accents, each substituting its own few phones a third of the time; a recogniser that adds
    # errors common to everyone. References from many tokens, test speakers from few.
    from experiments.rescore import scores
    K, rng = 39, np.random.default_rng(5)
    p = np.full(K, 1 / K)
    habits = {f"acc{a}": {c: rng.integers(K) for c in rng.choice(K, 6, replace=False)} for a in range(6)}
    common = {c: rng.integers(K) for c in rng.choice(K, 5, replace=False)}

    def speak(acc, n):
        C = np.zeros((K, K + 1))
        for c in rng.integers(0, K, n):
            r = habits[acc].get(c, c) if rng.random() < 1 / 3 else c
            r = common.get(r, r) if rng.random() < 0.2 else r
            C[c, r] += 1
        return C
    refs = {a: metrics.confusion_profile(speak(a, 20000), p)[0] for a in habits}
    hits = [scores(speak(a, 1500), refs, p)[1].argmax() == i for _ in range(5) for i, a in enumerate(sorted(habits))]
    assert np.mean(hits) > 0.9


def test_rescore_reads_saved_clips_and_counts_unknown_tokens(tmp_path):
    from experiments.e2_maps import AudioStore
    from experiments.rescore import recognise
    store = AudioStore(tmp_path)
    store.save(1, "hindi", "SVBI", "korean", "conditional shift", 1.0, ["u1", "u2"], ["a", "b"],
               [np.zeros(1600), np.zeros(800)], 16000)
    import soundfile as sf
    clips = [sf.read(store.root / r["path"], dtype="float32")[0] for r in __import__("csv").DictReader(open(store.manifest))]
    rec = lambda w: ([1, 2, 3], 1) if len(w) == 1600 else ([1, 2], 0)    # a recogniser that drops phone 3 in clip 2
    C, unknown = recognise(rec, clips, [[1, 2, 3], [1, 2, 3]])
    assert C[3, metrics.DELETION] == 1 and C[1, 1] == 2 and C[3, 3] == 1 and np.isclose(unknown, 1 / 6)


def test_paper_assets_takes_rescored_measures_as_differences_to_identity(tmp_path):
    from types import SimpleNamespace
    from experiments.e2_maps import COLUMNS
    from experiments.paper_assets import load_e2
    base = dict.fromkeys(COLUMNS, 0.5)
    rows = [base | dict(fold=1, source="hindi", target="korean", system=s, strength=a) for s, a in
            (("identity", 0.0), ("conditional shift", 1.0), ("placebo", 1.0))]
    write = lambda name, rs: (tmp_path / name).write_text(
        ",".join(rs[0]) + "\n" + "".join(",".join(str(v) for v in r.values()) + "\n" for r in rs))
    write("e2_maps.csv", rows)
    write("e2_maps_rescore.csv", [dict(fold=1, source="hindi", target="korean", system=s, strength=a,
                                       accent_phones=v, wer_native=w)
                                  for s, a, v, w in (("identity", 0.0, 0.1, 0.30), ("conditional shift", 1.0, 0.25, 0.20))])
    out = {r["system"]: r for r in load_e2(SimpleNamespace(test_folds=[1]), tmp_path / "e2_maps.csv")}
    assert np.isclose(out["conditional shift"]["d_accent_phones"], 0.15)
    assert np.isclose(out["conditional shift"]["d_wer_native"], -0.10)
    assert np.isnan(out["placebo"]["d_accent_phones"])                  # not rescored yet: missing, not zero


def test_paper_assets_reads_the_pilot_tables_without_changing_them(tmp_path):
    from experiments.common import style
    from experiments.paper_assets import pilot
    cols = ["probability", "hit", "target_w2", "trace"]
    rows = []
    for m, ends in (("Identity", (0.1, 0.4, 2.0, 5.0)), ("Centroid", (0.6, 0.38, 1.9, 5.0)),
                    ("Gaussian", (0.6, 0.35, 2.2, 6.0)), ("Entropic", (0.9, 0.1, 1.95, 0.7))):
        for lam in (0.0, 0.5, 1.0):
            v = [ends[i] if lam == 1.0 or m == "Identity" else (0.1, 0.4, 2.0, 5.0)[i] + lam * 0.0 for i in range(4)]
            if lam == 0.5 and m != "Identity":
                v[2] = 1.5                                           # the minimum of the distance curve
            r = dict(method=m, strength=lam) | dict(zip(cols, v))
            r |= {f"{c}_{e}": r[c] for c in ("probability", "hit", "target_w2") for e in ("low", "high")}
            rows.append(r)
    con = [dict(comparison="endpoint", method=m, relative_to="Identity", metric="target_w2", draws=10,
                estimate=-0.1, low=-0.3, high=0.1) for m in ("Centroid", "Gaussian", "Entropic")]
    con.append(dict(comparison="probability", method="Entropic", relative_to="Centroid", metric="hit", draws=10,
                    estimate=-0.1, low=-0.15, high=-0.05))
    for name, rs in (("curves.csv", rows), ("contrasts.csv", con)):
        (tmp_path / name).write_text(",".join(rs[0]) + "\n" + "".join(",".join(str(v) for v in r.values()) + "\n"
                                                                     for r in rs))
    (tmp_path / "figures").mkdir()
    num = {}
    pilot(num, tmp_path, style(), tables=tmp_path)
    assert num["pilot.hit.end.entropic"] == 0.1 and num["pilot.trace.identity"] == 5.0
    assert num["pilot.w2.min.centroid"] == 1.5 and num["pilot.w2.argmin.centroid"] == 0.5
    assert num["pilot.matched.hit.entropic_vs_centroid.lo"] == -0.15
    assert (tmp_path / "figures" / "fig_pilot.pdf").exists()
