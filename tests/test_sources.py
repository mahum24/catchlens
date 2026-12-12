from catchlens import sources


def test_every_source_states_a_licence():
    for source in sources.IMAGE_SOURCES:
        assert source.licence.strip()
        assert source.note.strip()


def test_the_two_domains_are_different():
    domains = {s.domain for s in sources.IMAGE_SOURCES}
    assert len(domains) == len(sources.IMAGE_SOURCES)


def test_every_rejected_source_gives_a_reason():
    assert sources.REJECTED
    for name, why in sources.REJECTED:
        assert name.strip() and len(why.split()) > 5


def test_looking_up_an_unknown_source_fails_loudly():
    try:
        sources.source("not a domain")
    except KeyError:
        return
    raise AssertionError("expected a KeyError")
