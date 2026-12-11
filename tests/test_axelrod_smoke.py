import axelrod as axl


def test_tit_for_tat_vs_defector():
    match = axl.Match((axl.TitForTat(), axl.Defector()), turns=5)
    match.play()
    assert match.final_score() == (4, 9)
