import alternate_runs as ar


def test_a_step_is_an_engine_and_its_extra_arguments():
    assert ar.parse_step("mock-a") == ("mock-a", [])
    assert ar.parse_step("mock-b --slots 16") == ("mock-b", ["--slots", "16"])


def test_the_default_order_alternates_and_gives_each_engine_the_same_number_of_runs():
    order = ar.alternating_order("mock-a", "mock-b", 3)
    assert order == ["mock-a", "mock-b", "mock-b", "mock-a", "mock-a", "mock-b"]
    assert order.count("mock-a") == order.count("mock-b") == 3
