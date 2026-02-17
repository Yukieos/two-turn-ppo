MATH_ZERO_SHOT_PROMPT = """You are a math expert. When you respond, respond only with the Solution of the final Problem, thinking step by step. At the end of the Solution, when you give your final answer, write it in the form "Final Answer: The final answer is $answer$. I hope it is correct."""
MATH_SELF_CORRECT_PROMPT = """There might be an error in the solution above because of lack of understanding of the question. Please correct the error, if any, and rewrite the solution. Only output the final solution! At the end of the Solution, when you give your final answer, write it in the form "Final Answer: The final answer is $answer$. I hope it is correct."""

def make_first_prompt(problem):
    return MATH_ZERO_SHOT_PROMPT + "\nProblem:\n" + problem + "\n"

def make_second_prompt(problem, first_solution):
    return (
        first_solution
        + "\n"
        + MATH_SELF_CORRECT_PROMPT
        + "\nProblem:\n"
        + problem
        + "\n"
    )
