import pytest

from logos_analysis.code_reading import read_code

FORMULA = "JobSat ~ C(RemoteWork) + Age"


@pytest.mark.parametrize(
    ("code", "expression", "formula"),
    [
        # the value follows its name to the call that made it, and the formula to its literal
        (
            "def analyze(df):\n"
            f"    f = '{FORMULA}'\n"
            "    fit = smf.ols(f, data=df).fit()\n"
            "    est = fit.params['RemoteWork']\n"
            "    return {'value': est, 'n': len(df)}\n",
            "est = fit.params['RemoteWork']",
            FORMULA,
        ),
        # the value is returned directly, and the model is written inline
        (
            f"def analyze(df):\n    return {{'value': smf.ols('{FORMULA}', df).fit().params[1]}}\n",
            "smf.ols('JobSat ~ C(RemoteWork) + Age', df).fit().params[1]",
            FORMULA,
        ),
        # a function inside analyze does not supply its return, and a bare return is no value
        (
            "def analyze(df):\n"
            "    def helper():\n"
            "        return 1\n"
            "    x = df['a'].mean()\n"
            "    return {'value': x}\n",
            "x = df['a'].mean()",
            None,
        ),
    ],
)
def test_the_returned_quantity_and_its_formula_are_read_from_the_source(
    code, expression, formula
):
    assert read_code(code) == {"expression": expression, "formula": formula}


@pytest.mark.parametrize(
    "code",
    [
        None,
        "",
        "def analyze(df:\n",  # does not parse
        "def other(df):\n    return {'value': 1}\n",  # no analyze
        "def analyze(df):\n    raise ValueError\n",  # analyze returns nothing
        "def analyze(df):\n    return\n",
        # the dict the code returns is changed after it was built: its first value is not the one
        "def analyze(df):\n"
        "    out = {'value': m.params['x']}\n"
        "    out['value'] = m.params['x:C(g)[T.yes]']\n"
        "    return out\n",
        "def analyze(df):\n    r = {}\n    r['value'] = m.params['x']\n    return r\n",
        "def analyze(df):\n    est = m.params['x']\n    est += 1\n    return {'value': est}\n",
    ],
)
def test_code_that_returns_no_value_has_no_reading(code):
    assert read_code(code) is None
