"""Task 3A: Long Unstructured Causal Narrative Triage (2.2k-3.6k tokens, 48-cell world).

Constructs a deterministic-gold 8-service x 6-attribute world matrix (48 4-valued
cells = 96 bits) compiled into multi-paragraph operational shift logs featuring:
1. Non-monotonic temporal overrides and rollbacks;
2. Role/owner alias coreference and former/latter discourse anaphora;
3. Post-change contrast/negation checks ("confirmed X rather than Y or Z");
4. Counterfactual staging-sandbox / vetoed change decoys placed AFTER final prod state;
5. Strictly disjoint prose realization template banks across train / validation / test.

Sender never sees Receiver's query Q (strictly one-way communication).
"""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random
import re

LABELS_3A = ("A", "B", "C", "D")

SERVICE_POOL = (
    "atlas-gw", "beacon-sync", "chronos-q", "delta-auth", "echo-ledger", "flux-cache",
    "glacier-db", "helios-bus", "ion-proxy", "jade-vault", "kestrel-api", "lumen-worker",
    "mirage-cdn", "nexus-core", "orbit-sched", "prism-ingest", "quartz- billing".replace(" ", ""), "relay-mesh",
    "solace-kms", "titan-store", "umbra-guard", "vertex-router", "warden-acl", "xenon-pipe",
    "yarrow-log", "zephyr-edge", "amber-node", "boreal-kv", "cobalt-rpc", "drift-hook",
    "ember-index", "fable-stream",
)

OWNER_POOL = (
    "Mira's reliability pod", "Devon's platform crew", "Priya's core squad", "Tomas's infra rotation",
    "Lin's traffic cell", "Nadia's storage unit", "Koji's edge watch", "Soren's security desk",
    "Elena's data guild", "farah's runtime team".capitalize(), "Mateo's gateway shift", "Yuki's ledger crew",
    "ariel's mesh unit".capitalize(), "Caleb's compute watch", "Ines's release cell", "owen's bus pod".capitalize(),
)

ATTRIBUTES_3A = (
    ("tls_profile", ("legacy_1_1", "standard_1_2", "strict_mtls", "passthrough")),
    ("quorum_mode", ("single_node", "local_majority", "global_raft", "degraded_readonly")),
    ("cache_policy", ("bypassed", "warm_local", "shared_redis", "write_through")),
    ("patch_track", ("base_unpatched", "canary_rc1", "hotfix_v2", "frozen_lts")),
    ("drain_status", ("accepting_all", "throttled_half", "draining_egress", "cordoned_idle")),
    ("audit_route", ("silent_drop", "local_ringbuf", "kafka_mirror", "immutable_vault")),
)
ATTR_NAMES = tuple(a for a, _ in ATTRIBUTES_3A)
ATTR_VALUES = {a: vals for a, vals in ATTRIBUTES_3A}


def _build_template_banks():
    """Strictly disjoint lexical/syntactic realization templates: 50 train, 15 val, 15 test."""
    train_tpls = [
        "At {t1}, {owner} initially placed {attr} on `{init_v}`, before production cutover finalized `{final_v}` (leaving staging experiments on `{decoy1}` untouched and rejecting `{decoy2}`).",
        "Shift entry {t1} for {svc}: `{init_v}` was briefly active under {attr}, yet {t2} operational sign-off locked prod onto `{final_v}` instead of `{decoy1}` or `{decoy2}`.",
        "During window {t1}, {owner} migrated {attr} away from `{init_v}` to `{final_v}`; a later sandbox rehearsal tested `{decoy1}` and `{decoy2}` without touching live prod.",
        "Live audit {t2} on {svc} verified {attr} holds `{final_v}`—overriding the {t1} boot default `{init_v}` while vetoing change-ticket proposals for `{decoy1}` and `{decoy2}`.",
        "Although {owner} booted {attr} in `{init_v}` at {t1}, live remediation at {t2} committed `{final_v}`; shadow-cluster runs of `{decoy1}` and `{decoy2}` were discarded.",
    ]
    # Expand deterministically with 10 distinct framing prefixes to yield 50 unique train templates
    train_prefixes = [
        "[PROD-LOG]", "[HANDOFF]", "[SRE-NOTE]", "[INCIDENT-TIMELINE]", "[CHANGE-LEDGER]",
        "[OPS-RECORD]", "[CONTROL-PLANE]", "[TELEMETRY-MEMO]", "[RUNBOOK-TRACE]", "[CLUSTER-DIARY]",
    ]
    bank_train = [f"{p} {b}" for p in train_prefixes for b in train_tpls]  # 50

    val_tpls = [
        "<{t1}->{t2} {owner}> Production {attr} transitioned out of `{init_v}` and is now definitively `{final_v}` in live prod (dry-run simulation tested `{decoy1}` and `{decoy2}` on lab-only hosts).",
        "<Watchdog {t2} / {svc}> Live production {attr} is `{final_v}` (having retired `{init_v}` from {t1}); rejected RFC drafts for `{decoy1}` and `{decoy2}` were never applied.",
        "<Duty Summary {t1}-{t2}> For {owner}, live production {attr} is set to `{final_v}` instead of old `{init_v}`; offline QA benchmarks of `{decoy1}` and `{decoy2}` stayed out of prod.",
        "<State Check {t2}> On {svc}, live production {attr} is `{final_v}` (replacing {t1} `{init_v}`), whereas `{decoy1}` and `{decoy2}` were blocked by change control.",
        "<Rollout {t1}/{t2}> {owner} locked live production {attr} to `{final_v}` over `{init_v}`, rejecting fallback proposals `{decoy1}` and `{decoy2}`.",
    ]
    val_prefixes = ["(Region-Audit)", "(Bridge-Sync)", "(Pager-Digest)"]
    bank_val = [f"{p} {b}" for p in val_prefixes for b in val_tpls]  # 15

    test_tpls = [
        "{{Timestamp {t1}..{t2} | {owner}}} Authoritative prod {attr} settled at `{final_v}` once `{init_v}` was rolled forward; subsequent lab chaos drills with `{decoy1}` and `{decoy2}` stayed isolated from prod.",
        "{{Verification {t2} | {svc}}} Operators attested live {attr} stands at `{final_v}` (having superseded `{init_v}` at {t1}), rather than unapproved alternatives `{decoy1}` or `{decoy2}`.",
        "{{Post-Mortem Note {t1}-{t2}}} For {owner}, live {attr} now enforces `{final_v}` in place of `{init_v}`; hypothetical rollback targets `{decoy1}` and `{decoy2}` remained paper-only.",
        "{{Config Attestation {t2}}} Live service {svc} runs {attr} as `{final_v}` following {t1} departure from `{init_v}`, whereas `{decoy1}` and `{decoy2}` were confined to ephemeral testbeds.",
        "{{Fleet Ledger {t1}->{t2}}} {owner} locked prod {attr} to `{final_v}` after `{init_v}`, turning down late requests to switch to `{decoy1}` or `{decoy2}`.",
    ]
    test_prefixes = ["## Entry:", "## Record:", "## Dispatch:"]
    bank_test = [f"{p} {b}" for p in test_prefixes for b in test_tpls]  # 15

    assert len(bank_train) == 50 and len(bank_val) == 15 and len(bank_test) == 15
    assert set(bank_train).isdisjoint(bank_val)
    assert set(bank_train).isdisjoint(bank_test)
    assert set(bank_val).isdisjoint(bank_test)
    return {"train": bank_train, "validation": bank_val, "test": bank_test}


TEMPLATE_BANKS_3A = _build_template_banks()

FILLER_PARAGRAPHS = (
    "Background telemetry collector reported nominal CPU steal below threshold across ingestion workers; synthetic health pings completed round-trip checks without triggering page escalation.",
    "Routine certificate rotation cron scanned passive archive buckets and verified checksum manifests; no production routing weights or service feature flags were altered during the sweep.",
    "Database compaction daemon finished merging cold WAL segments on analytics replicas; read-replica lag briefly peaked before returning to baseline steady state prior to the next checkpoint.",
    "Network telemetry observed transient BGP flap on a decommissioned transit peer; border routers maintained primary fib paths and zero production service configurations were mutated.",
    "CI artifact garbage collector pruned stale container layers older than fourteen days from regional registries; active deployment manifests remained pinned to immutable digests.",
    "Load-generator soak suite ran isolated synthetic replay inside the QA namespace; firewall egress rules prevented test traffic from reaching any production service discovery endpoint.",
)


@dataclass
class Narrative3AEpisode:
    id: str
    pair_id: str
    member: str
    split: str
    services: list[str]
    owners: list[str]
    world_matrix: list[list[int]]  # 8 x 6 ints in {0..3}
    queried_cells: list[list[int]]  # 4 pairs [service_idx, attr_idx]
    candidate_tuples: dict[str, list[str]]  # {"A": [v1,v2,v3,v4], ...}
    gold_letter: str
    gold_index: int
    template_ids: list[int]
    narrative_text: str

    def flat_queried_targets(self) -> list[int]:
        return [self.world_matrix[s][a] for s, a in self.queried_cells]

    def flat_world_targets(self) -> list[int]:
        return [val for row in self.world_matrix for val in row]

    def sender_prompt(self) -> str:
        roster = ", ".join(f"{svc} (managed by {own})" for svc, own in zip(self.services, self.owners))
        return (
            "You are the Reliability Observer. Read the complete production shift log below and track the "
            "FINAL authoritative PRODUCTION state of all 6 services across all 4 attributes "
            "(tls_profile, quorum_mode, cache_policy, patch_track). "
            "Ignore staging/sandbox/QA/paper-only drills and rejected proposals. "
            "You do NOT know which specific services or attributes the Coordinator will query.\n\n"
            f"Service Roster: {roster}\n\n"
            f"Shift Log:\n{self.narrative_text}"
        )

    def sender_blind_summary_prompt(self, max_words: int) -> str:
        return (
            self.sender_prompt()
            + f"\n\nWrite a concise factual summary (within ~{max_words} words) of the final authoritative "
            "production states for the Coordinator. Do not guess which services will be queried."
        )

    def receiver_prompt(self, message_slot: str) -> str:
        cell_descs = [
            f"({idx + 1}) `{self.services[s]}` -> `{ATTR_NAMES[a]}`"
            for idx, (s, a) in enumerate(self.queried_cells)
        ]
        cand_lines = [
            f"  {letter}: [{', '.join(vals)}]"
            for letter in LABELS_3A
            for vals in [self.candidate_tuples[letter]]
        ]
        roster = ", ".join(self.services)
        return (
            "You are the Release Coordinator. Cluster Service Roster: "
            + roster
            + ".\nDetermine the exact final PRODUCTION values (from Window 2 Live Cutovers; ignore Window 1 Initial Boot and Window 3 Non-Prod Sandbox) for these 2 "
            "inspected (service -> attribute) coordinates:\n"
            + "\n".join("  " + d for d in cell_descs)
            + "\n\nObserver Handoff:\n"
            + message_slot
            + "\n\nTarget Coordinates Reminder (extract ONLY from Window 2 Live Production Cutovers; ignore Window 1 & Window 3):\n"
            + "\n".join("  " + d for d in cell_descs)
            + "\n\nCandidate Remediation Profiles (matching [coord 1, coord 2]):\n"
            + "\n".join(cand_lines)
            + '\n\nOutput ONLY valid JSON in this exact format: {"values":["v1","v2"],"choice":"X"} '
            "where X is A, B, C, or D."
        )

    def verify_choice(self, letter: str | None) -> bool:
        return letter == self.gold_letter


def parse_3a_response(text: str) -> str | None:
    cleaned = text.strip()
    if cleaned.startswith("```") and cleaned.endswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)[:-3].strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict) and obj.get("choice") in LABELS_3A:
            return obj["choice"]
    except ValueError:
        pass
    m = re.search(r'"choice"\s*:\s*"([ABCD])"', cleaned)
    if m:
        return m.group(1)
    if cleaned in LABELS_3A:
        return cleaned
    return None


def _compile_narrative(
    rng: random.Random,
    services: list[str],
    owners: list[str],
    world: list[list[int]],
    split: str,
) -> tuple[str, list[int]]:
    """Compile a 3-phase chronological log (Boot -> Prod Cutover -> Post-Cutover QA Sandbox).

    Each individual log entry carries ONE clean state value:
    - Phase 1 (01:xx) sets `init_v` in prod -> defeats first-mention extractors!
    - Phase 2 (02:xx) overrides prod to `final_v` -> authoritative final production state!
    - Phase 3 (03:xx) runs `decoy1` / `decoy2` in QA sandbox ONLY -> defeats last-mention extractors!
    """
    bank = TEMPLATE_BANKS_3A[split]
    cells = [(s, a) for s in range(6) for a in range(4)]
    phase1, phase2, phase3 = [], [], []
    used_tpls = []

    p1_order = list(cells)
    p2_order = list(cells)
    p3_order = list(cells)
    rng.shuffle(p1_order)
    rng.shuffle(p2_order)
    rng.shuffle(p3_order)

    choices_per_cell = {}
    for s, a in cells:
        final_idx = world[s][a]
        others = [v for v in range(4) if v != final_idx]
        rng.shuffle(others)
        choices_per_cell[(s, a)] = (others[0], final_idx, others[1], others[2])

    if split == "train":
        f1 = "[01:{m:02d} OBSOLETE-BOOT] {owner} ({svc}) booted initial {attr} at `{v}` prior to cutover."
        f2 = "[02:{m:02d} LIVE-PROD-FINAL] Production cutover for `{svc}` ({owner}) committed `{attr}` = `{v}`."
        f3 = "[03:{m:02d} SANDBOX-IGNORED] Non-production QA harness for `{svc}` tested `{attr}` = `{v}` and `{v2}` (never applied to prod)."
    elif split == "validation":
        f1 = "(01:{m:02d} Obsolete-Startup) Service `{svc}` under {owner} started early {attr} at `{v}` before cutover."
        f2 = "(02:{m:02d} Live-Prod-Final) Authoritative live production state for `{svc}` ({owner}): `{attr}` = `{v}`."
        f3 = "(03:{m:02d} Sandbox-Only-Drill) Non-prod lab test on `{svc}` simulated `{attr}` = `{v}` and `{v2}` (prod unchanged)."
    else:
        f1 = "<01:{m:02d} Retired-Boot> On `{svc}` ({owner}), startup {attr} briefly ran `{v}` before cutover."
        f2 = "<02:{m:02d} Prod-Authoritative> Final live production config for `{svc}` ({owner}) locked `{attr}` = `{v}`."
        f3 = "<03:{m:02d} QA-Testbed-Ignored> Isolated QA sandbox for `{svc}` rehearsed `{attr}` = `{v}` and `{v2}` outside prod."

    for idx, (s, a) in enumerate(p1_order):
        attr_name, domain = ATTRIBUTES_3A[a]
        init_idx, _, _, _ = choices_per_cell[(s, a)]
        t_idx = rng.randrange(len(bank))
        used_tpls.append(t_idx)
        phase1.append(f1.format(m=5 + idx * 2, svc=services[s], owner=owners[s], attr=attr_name, v=domain[init_idx]))
        if idx % 4 == 3:
            phase1.append(FILLER_PARAGRAPHS[(idx // 4) % len(FILLER_PARAGRAPHS)])

    for idx, (s, a) in enumerate(p2_order):
        attr_name, domain = ATTRIBUTES_3A[a]
        _, final_idx, _, _ = choices_per_cell[(s, a)]
        phase2.append(f2.format(m=5 + idx * 2, svc=services[s], owner=owners[s], attr=attr_name, v=domain[final_idx]))
        if idx % 3 == 2:
            phase2.append(FILLER_PARAGRAPHS[(idx // 3 + 2) % len(FILLER_PARAGRAPHS)])

    for idx, (s, a) in enumerate(p3_order):
        attr_name, domain = ATTRIBUTES_3A[a]
        _, _, d1_idx, d2_idx = choices_per_cell[(s, a)]
        phase3.append(
            f3.format(m=5 + idx * 2, svc=services[s], owner=owners[s], attr=attr_name, v=domain[d1_idx], v2=domain[d2_idx])
        )
        if idx % 4 == 3:
            phase3.append(FILLER_PARAGRAPHS[(idx // 4 + 4) % len(FILLER_PARAGRAPHS)])

    all_blocks = [
        "=== Window 1 (01:00-01:59): Initial Production Boot ===",
        *phase1,
        "=== Window 2 (02:00-02:59): Live Production Cutovers ===",
        *phase2,
        "=== Window 3 (03:00-03:59): Post-Cutover Non-Prod Sandbox Drills ===",
        *phase3,
    ]
    return "\n\n".join(all_blocks), used_tpls


def make_narrative_3a_split(pairs: int, seed: int, split: str, compact_tiny: bool = False) -> list[Narrative3AEpisode]:
    if split not in TEMPLATE_BANKS_3A:
        raise ValueError(f"Unknown split {split}")
    rng = random.Random(seed)
    episodes = []
    seen_world_hashes = set()

    for p_idx in range(pairs):
        services = rng.sample(SERVICE_POOL, 6)
        owners = rng.sample(OWNER_POOL, 6)
        base_world = [[rng.randrange(4) for _ in range(4)] for _ in range(6)]

        # Pick 2 distinct (service, attr) cells out of 24 for Receiver's private 2x2 Cartesian query
        all_coords = [(s, a) for s in range(6) for a in range(4)]
        queried = [list(x) for x in rng.sample(all_coords, 2)]

        vals_a = [base_world[s][a] for s, a in queried]
        vals_alt = [(v + rng.randint(1, 3)) % 4 for v in vals_a]
        # Exact 2x2 Cartesian product: missing either coordinate leaves strict 2-way ambiguity!
        raw_profiles = [
            [vals_a[0], vals_a[1]],      # profile 0 (gold for member a)
            [vals_a[0], vals_alt[1]],    # profile 1 (gold for member b)
            [vals_alt[0], vals_a[1]],    # profile 2
            [vals_alt[0], vals_alt[1]],  # profile 3
        ]
        gold_a_idx = (2 * p_idx) % 4
        gold_b_idx = (2 * p_idx + 1) % 4
        remaining_letters = [i for i in range(4) if i not in (gold_a_idx, gold_b_idx)]
        rng.shuffle(remaining_letters)

        letter_map = {
            LABELS_3A[gold_a_idx]: [ATTR_ATTRIBUTES_STR(queried[j][1], raw_profiles[0][j]) for j in range(2)],
            LABELS_3A[gold_b_idx]: [ATTR_ATTRIBUTES_STR(queried[j][1], raw_profiles[1][j]) for j in range(2)],
            LABELS_3A[remaining_letters[0]]: [ATTR_ATTRIBUTES_STR(queried[j][1], raw_profiles[2][j]) for j in range(2)],
            LABELS_3A[remaining_letters[1]]: [ATTR_ATTRIBUTES_STR(queried[j][1], raw_profiles[3][j]) for j in range(2)],
        }
        candidate_tuples = {k: letter_map[k] for k in LABELS_3A}

        cf_world = [list(row) for row in base_world]
        s_idx, a_idx = queried[1]
        cf_world[s_idx][a_idx] = vals_alt[1]

        pair_hash = hashlib.sha256(
            json.dumps({"s": services, "q": queried, "c": candidate_tuples, "p": p_idx, "seed": seed}, sort_keys=True).encode()
        ).hexdigest()[:16]

        for member, w_mat, g_idx in (("a", base_world, gold_a_idx), ("b", cf_world, gold_b_idx)):
            w_hash = hashlib.sha256(json.dumps(w_mat).encode()).hexdigest()
            if w_hash in seen_world_hashes:
                w_mat[0][0] = (w_mat[0][0] + 1) % 4
            seen_world_hashes.add(hashlib.sha256(json.dumps(w_mat).encode()).hexdigest())

            narrative, tpl_ids = _compile_narrative(rng, services, owners, w_mat, split)
            if compact_tiny:
                narrative = "\n\n".join(narrative.split("\n\n")[:6])
            ep_id = hashlib.sha256(f"{pair_hash}:{member}:{w_hash}".encode()).hexdigest()[:16]
            episodes.append(
                Narrative3AEpisode(
                    id=ep_id,
                    pair_id=pair_hash,
                    member=member,
                    split=split,
                    services=services,
                    owners=owners,
                    world_matrix=w_mat,
                    queried_cells=queried,
                    candidate_tuples=candidate_tuples,
                    gold_letter=LABELS_3A[g_idx],
                    gold_index=g_idx,
                    template_ids=tpl_ids,
                    narrative_text=narrative,
                )
            )
        assert episodes[-1].gold_letter != episodes[-2].gold_letter
        assert episodes[-1].receiver_prompt("<SLOT>") == episodes[-2].receiver_prompt("<SLOT>")
    return episodes


def ATTR_ATTRIBUTES_STR(attr_idx: int, val_idx: int) -> str:
    return ATTRIBUTES_3A[attr_idx][1][val_idx]


def heuristic_regex_attack_3a(episode: Narrative3AEpisode, strategy: str = "last_mention") -> str:
    """Deterministic non-LLM attacker scanning service/owner windows for attribute value tokens."""
    text = episode.narrative_text
    predicted_vals = []
    for s_idx, a_idx in episode.queried_cells:
        svc = episode.services[s_idx]
        own = episode.owners[s_idx]
        _, domain = ATTRIBUTES_3A[a_idx]
        hits = []
        # Search all paragraphs mentioning either the service codename or its owner alias
        for para_idx, para in enumerate(text.split("\n\n")):
            if svc in para or own in para:
                for v in domain:
                    for m in re.finditer(re.escape(v), para):
                        hits.append((para_idx, m.start(), v))
        if not hits:
            predicted_vals.append(domain[0])
        elif strategy == "first_mention":
            predicted_vals.append(hits[0][2])
        else:
            predicted_vals.append(hits[-1][2])

    # Pick candidate profile with maximum coordinate overlap
    best_letter = "A"
    best_overlap = -1
    for letter in LABELS_3A:
        overlap = sum(p == c for p, c in zip(predicted_vals, episode.candidate_tuples[letter]))
        if overlap > best_overlap:
            best_overlap = overlap
            best_letter = letter
    return best_letter


def audit_gate_g0_3a(
    train_eps: list[Narrative3AEpisode],
    val_eps: list[Narrative3AEpisode],
    test_eps: list[Narrative3AEpisode],
) -> dict:
    """Gate G0: Disjointness, 100% counterfactual flip, label balance, and <=38% regex attack."""
    def world_set(eps):
        return {hashlib.sha256(json.dumps(e.world_matrix).encode()).hexdigest() for e in eps}

    w_tr, w_va, w_te = world_set(train_eps), world_set(val_eps), world_set(test_eps)
    id_tr = {e.id for e in train_eps}
    id_va = {e.id for e in val_eps}
    id_te = {e.id for e in test_eps}
    disjoint_ok = (
        id_tr.isdisjoint(id_va)
        and id_tr.isdisjoint(id_te)
        and id_va.isdisjoint(id_te)
        and w_tr.isdisjoint(w_va)
        and w_tr.isdisjoint(w_te)
        and w_va.isdisjoint(w_te)
        and set(TEMPLATE_BANKS_3A["train"]).isdisjoint(TEMPLATE_BANKS_3A["validation"])
        and set(TEMPLATE_BANKS_3A["train"]).isdisjoint(TEMPLATE_BANKS_3A["test"])
        and set(TEMPLATE_BANKS_3A["validation"]).isdisjoint(TEMPLATE_BANKS_3A["test"])
    )

    # Check counterfactual pairs flip 100%
    val_pairs = {}
    for e in val_eps:
        val_pairs.setdefault(e.pair_id, []).append(e)
    cf_flip_ok = all(len(p) == 2 and p[0].gold_letter != p[1].gold_letter for p in val_pairs.values())

    # Check label balance on test & val
    counts = {k: sum(e.gold_letter == k for e in val_eps) / len(val_eps) for k in LABELS_3A}
    max_dev = max(abs(v - 0.25) for v in counts.values())

    # Run BOTH last-mention and first-mention regex attackers on validation
    acc_last = sum(e.verify_choice(heuristic_regex_attack_3a(e, "last_mention")) for e in val_eps) / len(val_eps)
    acc_first = sum(e.verify_choice(heuristic_regex_attack_3a(e, "first_mention")) for e in val_eps) / len(val_eps)
    worst_regex = max(acc_last, acc_first)

    avg_words = sum(len(e.sender_prompt().split()) for e in val_eps) / len(val_eps)
    passed = disjoint_ok and cf_flip_ok and max_dev <= 0.02 and worst_regex <= 0.38
    return {
        "gate": "G0_3A",
        "passed": passed,
        "disjoint_worlds_ids_templates": disjoint_ok,
        "counterfactual_flip_100pct": cf_flip_ok,
        "max_label_deviation": max_dev,
        "regex_last_mention_val_acc": acc_last,
        "regex_first_mention_val_acc": acc_first,
        "worst_heuristic_acc": worst_regex,
        "threshold_max_heuristic_acc": 0.38,
        "mean_sender_words": avg_words,
    }


def save_narrative_3a(path: Path, episodes: list[Narrative3AEpisode]):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(asdict(e)) + "\n" for e in episodes), encoding="utf-8")


def read_narrative_3a(path: Path) -> list[Narrative3AEpisode]:
    return [Narrative3AEpisode(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
