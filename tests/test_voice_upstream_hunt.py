"""Upstream capability discovery for an audio.cpp resolution miss.

The live gate already exists: `audio_cpp_catalog()` reads `model_specs` from
the selected runtime and falls back to the bundled fixtures when none is
installed. What was missing is the question a miss leaves open — whether a
newer upstream revision declares the family — so these tests pin the hunt, its
honest negatives, and the plan surface that reports it.

Every test is offline: GitHub and the runtime lifecycle are replaced at their
existing seams rather than reached over the network.
"""
import json

import pytest

from agentquantix import actions, archsupport, voice
from agentquantix.pipeline import voice_release


REPO = "CohereLabs/cohere-transcribe-2.0-nano"
REVISION = "a" * 40
INSTALLED = "b" * 40

# A spec that does NOT name the Hub repository, so the lead can only be found
# by the same fuzzy matcher that runs after a real update. A hunt that used a
# looser rule would promise a resolution the update cannot deliver.
COHERE_SPEC = {
    "family": "cohere_asr2",
    "display_name": "Cohere Transcribe 2.0",
    "category": "asr",
    "status": "supported",
    "tasks": ["asr"],
    "languages": ["en"],
    "sources": [{"format": "safetensors", "roots": {"model": "."}}],
    "packages": [],
}

COHERE_ASR_SPEC = {
    "family": "cohere_asr",
    "display_name": "Cohere Transcribe 2.0",
    "category": "asr",
    "status": "supported",
    "tasks": ["asr"],
    "sources": [{"format": "safetensors", "roots": {"model": "."}}],
    "packages": [],
}

UNRELATED_SPEC = {
    "family": "kokoro_tts",
    "display_name": "Kokoro TTS",
    "category": "tts",
    "status": "supported",
    "tasks": ["tts"],
    "sources": [{"format": "safetensors", "roots": {"model": "."}}],
    "packages": [],
}

LISTING = ["cohere_asr2.json", "kokoro_tts.json", "qwen3_asr.json",
           "bs_roformer.json", "htdemucs.json"]


class FakeManager:
    """Stands in for RuntimeManager at both of its call sites."""

    def __init__(self, check):
        self._check = check

    def inspect(self, engine, verify=False):
        return None                     # no runtime installed -> bundled specs

    def check_update(self, engine):
        return self._check


def _available(**overrides):
    check = {"engine": "audio.cpp", "status": "available",
             "installed_revision": INSTALLED,
             "target": {"revision": REVISION, "ref": "v0.9.8",
                        "channel": "stable", "repository": "0xShug0/audio.cpp"}}
    check.update(overrides)
    return check


@pytest.fixture
def github(monkeypatch):
    """Serve an upstream model_specs catalog; record what was downloaded."""
    fetched = []
    listing = list(LISTING)

    def _json(url, timeout=20):
        if "/contents/model_specs" in url:
            return [{"name": name} for name in listing]
        raise AssertionError(f"unexpected GitHub call: {url}")

    def _text(url, timeout=20):
        name = url.rsplit("/", 1)[-1]
        fetched.append(name)
        if name == "cohere_asr2.json":
            return json.dumps(COHERE_SPEC)
        if name == "cohere_asr.json":
            return json.dumps(COHERE_ASR_SPEC)
        if name == "kokoro_tts.json":
            return json.dumps(UNRELATED_SPEC)
        return json.dumps({"family": "unknown", "tasks": ["asr"],
                           "sources": [], "packages": []})

    monkeypatch.setattr(archsupport, "_github_json", _json)
    monkeypatch.setattr(archsupport, "_github_text", _text)
    return fetched, listing


def _install(monkeypatch, check):
    import agentquantix.runtimes as runtimes
    monkeypatch.setattr(runtimes, "RuntimeManager",
                        lambda *a, **k: FakeManager(check))


# =====================================================
# the lead
# =====================================================
def test_upstream_lead_is_actionable_and_names_the_target(monkeypatch, github):
    _install(monkeypatch, _available())
    lead = voice.find_upstream_family_lead(REPO)
    assert lead is not None
    assert lead["kind"] == "upstream-release"
    # An already-merged upstream revision is a real capability, unlike a fork
    # or open PR, which stay leads.
    assert lead["actionable"] is True
    assert lead["family"] == "cohere_asr2"
    assert lead["track"] == voice.ASR
    assert lead["revision"] == REVISION
    assert lead["ref"] == "v0.9.8"
    assert lead["installed_revision"] == INSTALLED
    # The runtime gate needs an exact immutable revision to act on.
    assert REVISION in lead["next"]
    assert "aqx runtime update audio.cpp" in lead["next"]


def test_hunt_fetches_the_whole_upstream_catalog(monkeypatch, github):
    _install(monkeypatch, _available())
    fetched, listing = github
    assert voice.find_upstream_family_lead(REPO) is not None
    # A name-filtered subset answers a different question: two families can
    # tie only once the rest of the catalog is present, so a subset would
    # report a clean win that becomes an ambiguity after the recommended
    # update. The lead has to describe what the update will actually do.
    assert sorted(fetched) == sorted(listing)


def test_ambiguous_upstream_families_are_reported_honestly(monkeypatch, github):
    _install(monkeypatch, _available())
    _, listing = github
    listing.append("cohere_asr.json")     # a second family that ties
    lead = voice.find_upstream_family_lead(REPO)
    assert lead is not None
    # Upstream really does declare the capability, so the update is worth
    # making and the lead stays actionable...
    assert lead["actionable"] is True
    # ...but the update alone does not make the model resolve, and claiming
    # it would is exactly the mistake a subset fetch would have caused.
    assert lead["resolves_after_update"] is False
    assert lead["family"] is None
    assert lead["backend_id"] is None
    assert sorted(lead["families"]) == ["cohere_asr", "cohere_asr2"]
    # The user is told the real next step rather than a dead end.
    assert "--family" in lead["next"]
    assert REVISION in lead["next"]


def test_explicit_family_settles_the_ambiguity(monkeypatch, github):
    _install(monkeypatch, _available())
    _, listing = github
    listing.append("cohere_asr.json")
    assert voice.find_upstream_family_lead(REPO)["resolves_after_update"] is False
    lead = voice.find_upstream_family_lead(REPO, family="cohere_asr2")
    assert lead["family"] == "cohere_asr2"
    assert lead["track"] == voice.ASR
    assert lead["resolves_after_update"] is True
    assert lead["backend_id"] == "audiocpp-cohere_asr2-asr"


def test_lead_uses_the_same_matcher_as_a_real_update(monkeypatch, github):
    _install(monkeypatch, _available())
    lead = voice.find_upstream_family_lead(REPO)
    # The backend the hunt reports must be exactly what the resolver returns
    # once that spec is installed, or the lead is a promise the update breaks.
    backends = voice._audio_cpp_backends((COHERE_SPEC,))
    resolved = voice._resolve_audio_cpp_backend(REPO, backends, {})
    assert resolved is not None
    assert resolved.id == lead["backend_id"]


# =====================================================
# honest negatives
# =====================================================
def test_no_lead_when_upstream_already_matches_installed(monkeypatch):
    _install(monkeypatch, _available(status="current"))
    # Upstream is what is installed, so the miss is real and no lead exists.
    assert voice.find_upstream_family_lead(REPO) is None


def test_no_lead_when_the_update_check_is_unavailable(monkeypatch):
    _install(monkeypatch, {"engine": "audio.cpp", "status": "unavailable",
                           "error": "URLError: offline"})
    # An unanswered question is not evidence of support.
    assert voice.find_upstream_family_lead(REPO) is None


def test_no_lead_when_upstream_lacks_the_family(monkeypatch, github):
    _install(monkeypatch, _available())
    # A repository whose name matches nothing upstream gets no lead.
    assert voice.find_upstream_family_lead("someone/entirely-unrelated-thing") is None


def test_no_lead_when_the_listing_is_unreachable(monkeypatch):
    _install(monkeypatch, _available())
    monkeypatch.setattr(archsupport, "_github_json", lambda url, timeout=20: None)
    # A rate-limited or offline GitHub degrades to no lead, never an error.
    assert voice.find_upstream_family_lead(REPO) is None


def test_no_lead_when_a_spec_is_unreadable(monkeypatch):
    _install(monkeypatch, _available())
    monkeypatch.setattr(archsupport, "_github_json",
                        lambda url, timeout=20: [{"name": "cohere_asr2.json"}])
    monkeypatch.setattr(archsupport, "_github_text",
                        lambda url, timeout=20: None)
    assert voice.find_upstream_family_lead(REPO) is None


def test_no_hunt_when_the_repository_already_resolves(monkeypatch):
    called = []

    class Exploding(FakeManager):
        def check_update(self, engine):
            called.append(engine)
            raise AssertionError("must not check for updates on a resolved model")

    import agentquantix.runtimes as runtimes
    monkeypatch.setattr(runtimes, "RuntimeManager",
                        lambda *a, **k: Exploding(_available()))
    # A supported Qwen3-TTS checkpoint resolves from the bundled catalog.
    assert voice.find_upstream_family_lead(
        "Qwen/Qwen3-TTS-12Hz-1.7B-Base", track=voice.TTS) is None
    assert called == []


def test_hunt_survives_a_failed_update_check(monkeypatch):
    import agentquantix.runtimes as runtimes

    class Busy(FakeManager):
        def check_update(self, engine):
            # A runtime held by another job, or a state file that cannot be
            # locked, is a normal condition on a busy machine.
            raise RuntimeError("runtime is busy; lock: audio.cpp.lock")

    monkeypatch.setattr(runtimes, "RuntimeManager",
                        lambda *a, **k: Busy(_available()))
    # The catalog still reads, so this really is a miss; the hunt must degrade
    # to no lead rather than turn a clear answer into an exception.
    assert voice.find_upstream_family_lead(REPO) is None


# =====================================================
# the plan surface
# =====================================================
def test_voice_plan_reports_the_upstream_lead(monkeypatch):
    lead = {"kind": "upstream-release", "actionable": True,
            "backend": "audio.cpp", "ref": "v0.9.8", "revision": REVISION,
            "family": "cohere_asr2", "track": "asr",
            "families": ["cohere_asr2"],
            "next": f"aqx runtime update audio.cpp --revision {REVISION}"}
    monkeypatch.setattr(voice, "find_upstream_family_lead",
                        lambda *a, **k: lead)
    monkeypatch.setattr(voice_release, "find_backend_forks", lambda repo: [])

    plan = actions.voice_plan(REPO)
    assert plan["status"] == "blocked"
    assert plan["upstream_lead"] == lead
    # Upstream ranks ahead of fork/PR leads: it is a merged capability.
    assert plan["fork_leads"][0] is lead
    assert "cohere_asr2" in plan["next"]
    assert "aqx runtime update audio.cpp" in plan["next"]


def test_voice_plan_names_the_families_when_upstream_is_ambiguous(monkeypatch):
    lead = {"kind": "upstream-release", "actionable": True,
            "backend": "audio.cpp", "ref": "v0.9.8", "revision": REVISION,
            "family": None, "track": None, "backend_id": None,
            "families": ["cohere_asr", "cohere_asr2"],
            "resolves_after_update": False,
            "next": f"aqx runtime update audio.cpp --revision {REVISION}"}
    monkeypatch.setattr(voice, "find_upstream_family_lead",
                        lambda *a, **k: lead)
    monkeypatch.setattr(voice_release, "find_backend_forks", lambda repo: [])

    plan = actions.voice_plan(REPO)
    assert plan["upstream_lead"]["family"] is None
    # An unresolved family must never surface as the string "None".
    assert "None" not in plan["next"]
    assert "cohere_asr" in plan["next"] and "cohere_asr2" in plan["next"]


def test_voice_plan_keeps_fork_leads_when_upstream_has_nothing(monkeypatch):
    fork = {"kind": "publisher-fork", "actionable": False,
            "repo": "org/audio.cpp", "ref": "model/x"}
    monkeypatch.setattr(voice, "find_upstream_family_lead", lambda *a, **k: None)
    monkeypatch.setattr(voice_release, "find_backend_forks", lambda repo: [fork])

    plan = actions.voice_plan(REPO)
    assert plan["upstream_lead"] is None
    assert plan["fork_leads"] == [fork]
    # An unproven lead must still say what it has not proven.
    assert "converter" in plan["next"]


def test_no_fork_hunt_disables_the_upstream_check_too(monkeypatch):
    def explode(*a, **k):
        raise AssertionError("--no-fork-hunt must not reach GitHub")

    monkeypatch.setattr(voice, "find_upstream_family_lead", explode)
    monkeypatch.setattr(voice_release, "find_backend_forks", explode)

    plan = actions.voice_plan(REPO, hunt_forks=False)
    assert plan["status"] == "blocked"
    assert plan["fork_hunt"] == "disabled"
    assert plan["upstream_lead"] is None
    assert plan["fork_leads"] == []


# =====================================================
# CLI-level regression: the hunt must be reachable from `aqx plan`
# =====================================================
def _hub_metadata(monkeypatch):
    """What the Hub actually reports for the Cohere checkpoint."""
    from agentquantix.tasks import router
    monkeypatch.setattr(router, "hub_metadata", lambda repo_id: {
        "pipeline_tag": "automatic-speech-recognition",
        "library_name": "transformers",
        "tags": ["transformers", "automatic-speech-recognition"],
        "model_type": "cohere_asr",
        "architectures": ["CohereTranscribeForConditionalGeneration"],
    })


def test_cli_plan_reaches_the_upstream_lead_without_a_task(monkeypatch, github):
    _, listing = github
    listing.append("cohere_asr.json")     # the real upstream catalog ties
    _hub_metadata(monkeypatch)
    _install(monkeypatch, _available())
    monkeypatch.setattr(voice_release, "find_backend_forks", lambda repo: [])
    # The route derives the ASR task from the Hub tag, so this is the path
    # `aqx plan <model>` takes. It used to resolve a wrong family, skip the
    # blocked branch entirely, and die in source_metadata.
    result = actions.plan([REPO])
    entry = result["releases"][0]["plan"]
    assert entry["status"] == "blocked"
    assert entry["upstream_lead"] is not None
    assert sorted(entry["upstream_lead"]["families"]) == [
        "cohere_asr", "cohere_asr2"]
    assert entry["upstream_lead"]["resolves_after_update"] is False


def test_cli_plan_reaches_the_upstream_lead_with_an_explicit_asr_task(
        monkeypatch, github):
    _, listing = github
    listing.append("cohere_asr.json")
    _hub_metadata(monkeypatch)
    _install(monkeypatch, _available())
    monkeypatch.setattr(voice_release, "find_backend_forks", lambda repo: [])
    # `--task automatic-speech-recognition` used to return status "ready" for
    # fun_asr_nano, which skipped the hunt and sent the model to the wrong
    # converter.
    result = actions.plan([REPO], task="automatic-speech-recognition")
    entry = result["releases"][0]["plan"]
    assert entry["status"] == "blocked"
    assert entry["upstream_lead"] is not None
    assert entry["upstream_lead"]["family"] is None
    # The wrong family must not come back as a route either.
    assert result["routes"][0]["family"] is None


def test_generic_size_token_cannot_resolve_a_different_family():
    # "nano" is the only token "cohere-transcribe-2.0-nano" shares with
    # fun_asr_nano, and at the track-narrowed threshold that is exactly 12
    # points — enough to pass the gate and then fail in source_metadata.
    assert voice.backend_for(REPO, track=voice.ASR) is None
    allowed, _, backend = voice.execution_gate(REPO, track=voice.ASR)
    assert not allowed and backend is None
    # A real family match still resolves through the compact substring score,
    # which token filtering does not touch.
    assert voice.backend_for("FunAudioLLM/fun-asr-nano", track=voice.ASR) is not None


def test_gguf_repository_gets_no_fuzzy_candidates():
    backends = voice._audio_cpp_backends((COHERE_SPEC,))
    # The guard must hold on the direct fallback path the hunt uses, not only
    # inside the resolver.
    assert voice._audio_cpp_fuzzy_candidates(
        "someone/cohere-transcribe-gguf", backends) == []
    assert voice._audio_cpp_fuzzy_candidates(REPO, backends) != []


def test_partial_catalog_fetch_fails_closed(monkeypatch):
    _install(monkeypatch, _available())
    monkeypatch.setattr(
        archsupport, "_github_json",
        lambda url, timeout=20: [{"name": "cohere_asr2.json"},
                                 {"name": "cohere_asr.json"}])

    def _text(url, timeout=20):
        return json.dumps(COHERE_SPEC) if url.endswith("cohere_asr2.json") else None

    monkeypatch.setattr(archsupport, "_github_text", _text)
    # The dropped spec is the one that would have tied, so a partial catalog
    # would report a clean win that the real update turns into an ambiguity.
    assert voice.find_upstream_family_lead(REPO) is None


def test_source_metadata_resolves_with_the_callers_track(monkeypatch):
    from agentquantix.pipeline import voice_release as vr
    seen = {}

    def _backend_for(repo_id, track=None, family=None):
        seen["track"] = track
        return None

    monkeypatch.setattr(vr.voice, "backend_for", _backend_for)
    monkeypatch.setattr(vr.voice, "execution_gate",
                        lambda repo_id, track=None, family=None:
                        (False, "unsupported", None))
    with pytest.raises(vr.voice.VoiceValidationError):
        vr.source_metadata(REPO, track=voice.ASR)
    # Resolution narrows its threshold when a track is known; re-resolving
    # without one rejects a source the caller already accepted.
    assert seen["track"] == voice.ASR


# =====================================================
# the live gate it feeds
# =====================================================
def test_bundled_fallback_when_no_runtime_is_installed(monkeypatch):
    _install(monkeypatch, _available())
    catalog = voice.audio_cpp_catalog()
    # With no installation the shipped pinned catalog is the baseline, and it
    # must not claim the family that only upstream declares.
    assert catalog["revision"] is None
    assert "cohere_asr2" not in catalog["registry"]
    assert voice.backend_for(REPO) is None
