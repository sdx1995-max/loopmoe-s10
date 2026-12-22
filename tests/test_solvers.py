"""Tests for the deterministic symbolic solvers used by the Dispatcher."""
from loopmoe.dispatcher import Dispatcher, RouteDecision, route_instruction
from loopmoe.tools.solvers import solve_symbolic


def test_boolean_expression_solver():
    assert solve_symbolic("False and not True and True and False is") == ("symbolic_boolean", "False")
    assert solve_symbolic("True and not not ( not False ) is") == ("symbolic_boolean", "True")
    assert solve_symbolic("not ( True ) and ( True ) is") == ("symbolic_boolean", "False")


def test_arithmetic_expression_solver():
    assert solve_symbolic("((-1 + 2 + 9 * 5) - (-2 + -4 + -4 * -7)) =") == ("symbolic_arith", "24")
    assert solve_symbolic("((5 * 6 + -6 - 8) * (-5 - 6 - 5 - -4)) =") == ("symbolic_arith", "-192")


def test_logical_deduction_solver():
    q = ("The following paragraphs each describe a set of three objects arranged in a fixed order. "
         "The statements are logically consistent within each paragraph. On a branch, there are three birds: "
         "a blue jay, a quail, and a falcon. The falcon is to the right of the blue jay. "
         "The blue jay is to the right of the quail. Options: "
         "(A) The blue jay is the second from the left (B) The quail is the second from the left "
         "(C) The falcon is the second from the left")
    assert solve_symbolic(q) == ("logical_deduction", "(A)")
    q2 = ("The following paragraphs each describe a set of three objects arranged in a fixed order. "
          "The statements are logically consistent within each paragraph. In an antique car show, there are three "
          "vehicles: a motorcyle, a limousine, and a convertible. The motorcyle is newer than the limousine. "
          "The convertible is newer than the motorcyle. Options: "
          "(A) The motorcyle is the oldest (B) The limousine is the oldest (C) The convertible is the oldest")
    assert solve_symbolic(q2) == ("logical_deduction", "(B)")


def test_object_counting_solver():
    q = ("I have a flute, a piano, a trombone, four stoves, a violin, an accordion, a clarinet, a drum, "
         "two lamps, and a trumpet. How many musical instruments do I have?")
    assert solve_symbolic(q) == ("object_counting", "8")
    q2 = ("I have an apple, three bananas, a strawberry, a peach, three oranges, a plum, a raspberry, "
          "two grapes, a nectarine, and a blackberry. How many fruits do I have?")
    assert solve_symbolic(q2) == ("object_counting", "15")
    q3 = "I have a fridge, a chair, and a microwave. How many objects do I have?"
    assert solve_symbolic(q3) == ("object_counting", "3")


def test_dispatcher_solver_mode_without_model():
    disp = Dispatcher(core_ckpt="does-not-exist.pt", tool_ckpt="does-not-exist.pt", device="cpu")
    r = disp.answer("((5 * 6 + -6 - 8) * (-5 - 6 - 5 - -4)) =")
    assert r["answer"] == "-192" and r["route"].mode == "solver"
    r2 = disp.answer("False and not True and True and False is")
    assert r2["answer"] == "False"
