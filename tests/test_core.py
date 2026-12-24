from fwq.data import leak, numbers, operands
from fwq.run import SCALES, evaluate, match, parse


def test_evaluate_is_arithmetic_only():
    assert evaluate("(120-100)/100") == 0.2
    assert evaluate("-5 + 1,000") == 995
    assert evaluate("") is None
    assert evaluate("1/0") is None
    assert evaluate("__import__('os').getcwd()") is None
    assert evaluate("9**9**9") is None


def test_match():
    assert match(0.2, 0.2) and not match(20, 0.2) and match(20, 0.2, SCALES)
    assert not match(-0.2, 0.2, SCALES)
    assert not match(None, 0.0)
    assert not match(0.21, 0.2, SCALES)


def test_operands_and_leak():
    prog = "subtract(5829, 5735), divide(#0, const_100)"
    assert operands(prog) == {5829.0, 5735.0}
    f = {"qa": {"program": prog}}
    assert leak({"question": "change from 2014 to 2015?"}, f) == "clean"
    assert leak({"question": "given 5,829 in 2015?"}, f) == "some"
    assert leak({"question": "from 5735 to 5,829.?"}, f) == "all"
    assert numbers("$ 1,234.5 and 7.") == {1234.5, 7.0}


def test_parse():
    assert parse("I need data.\nSEARCH: net sales 2007\nRESULT fake\nEXPRESSION: 1")[:2] == ("SEARCH", "net sales 2007")
    assert parse("**EXPRESSION:** (5-4)/4\nEVIDENCE: AB/2010/page_1.pdf") == ("EXPRESSION", "(5-4)/4", ["AB/2010/page_1.pdf"])
    assert parse("no action here")[0] is None
    assert parse("OPEN: AB/2010/page_1.pdf\nEXPRESSION: 5-4", final=True)[:2] == ("EXPRESSION", "5-4")
