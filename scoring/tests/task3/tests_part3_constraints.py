try:
    from constraints import (
        Constraint,
        CheckResult,
        check_statement,
        extract_constraints,
        filter_statements,
        is_tautology,
    )
except ImportError:
    from task3.constraints import (
        Constraint,
        CheckResult,
        check_statement,
        extract_constraints,
        filter_statements,
        is_tautology,
    )


def test_01_polarity_flipped():
    result = check_statement(
        "Пароль должен быть не менее 14 дней",
        "срок первичного пароля — не более 14 дней",
    )
    assert result.ok is False
    assert result.reason == "polarity_flipped"


def test_02_same_polarity_ok():
    result = check_statement(
        "срок первичного пароля не более 14 дней",
        "срок первичного пароля — не более 14 дней",
    )
    assert result.ok is True
    assert result.reason == "ok"


def test_03_stazh_and_money():
    result = check_statement(
        "При стаже от 1 до 3 лет не более 100 000 руб.",
        "При стаже от 1 до 3 лет — не более 100 000 руб.",
    )
    assert result.ok is True
    assert result.reason == "ok"


def test_04_number_without_polarity_phrase():
    result = check_statement(
        "Работодатель выплачивает пособие за первые 3 дня",
        "пособие за первые 3 дня листка нетрудоспособности",
    )
    assert result.ok is True
    assert result.reason == "no_constraint"


def test_05_tautology_true():
    assert is_tautology("После смены пароля необходимо немедленно выполнить его смену") is True


def test_06_tautology_false():
    assert is_tautology(
        "После увольнения работнику выплачивается компенсация за неиспользованный отпуск"
    ) is False


def test_07_extract_not_later_than():
    constraints = extract_constraints(
        "не позднее, чем за 14 дней, до даты предполагаемого увольнения"
    )
    assert any(
        c.number == "14" and c.unit == "дней" and c.polarity == "max"
        for c in constraints
    ), constraints


def test_08_filter_statements():
    passed, rejected = filter_statements(
        [
            "Пароль должен быть не менее 14 дней",
            "Пароль: минимум 14 символов",
            "Ok",
        ],
        "не более 14 дней, не менее 14 символов",
    )
    assert any("минимум 14 символов" in item for item in passed), passed
    assert any(item["reason"] == "polarity_flipped" for item in rejected), rejected


def _run_all() -> int:
    tests = [
        (name, obj)
        for name, obj in sorted(globals().items())
        if name.startswith("test_") and callable(obj)
    ]
    failed = 0
    for name, test in tests:
        try:
            test()
            print(f"PASS {name}")
        except Exception as exc:
            failed += 1
            print(f"FAIL {name}: {exc!r}")
    print(f"\n{len(tests) - failed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
