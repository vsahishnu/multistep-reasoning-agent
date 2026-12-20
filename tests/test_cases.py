"""Evaluation questions. expect: any of these strings in the answer counts as correct
(lower-cased, spaces collapsed). It is a loose check; the log keeps the full answer."""

EASY = [
    {"q": "If a train leaves at 14:30 and arrives at 18:05, how long is the journey?",
     "expect": ["3 hours 35", "3 hours and 35", "3h 35", "215 minutes"]},
    {"q": "Alice has 3 red apples and twice as many green apples as red. How many apples does she have in total?",
     "expect": ["9"]},
    {"q": "A meeting needs 60 minutes. There are free slots: 09:00–09:30, 09:45–10:30, 11:00–12:00. Which slots can fit the meeting?",
     "expect": ["11:00"]},
    {"q": "A shirt costs $25 and is discounted by 20%. What is the sale price?", "expect": ["20"]},
    {"q": "What is 17% of 250?", "expect": ["42.5"]},
    {"q": "A movie starts at 19:40 and lasts 2 hours 50 minutes. What time does it end?", "expect": ["22:30", "10:30 pm"]},
    {"q": "What is the area of a rectangle that is 8 m long and 5 m wide?", "expect": ["40"]},
    {"q": "What is the average of 4, 8, 15 and 23?", "expect": ["12.5"]},
]

TRICKY = [
    {"q": "A night shift starts at 22:15 and ends at 06:45 the next morning. How long is the shift?",
     "expect": ["8 hours 30", "8 hours and 30", "8h 30", "510 minutes", "8.5 hours"]},
    {"q": "Tom reads 12 pages a day. How many days does he need to finish a 150-page book?", "expect": ["13"]},
    {"q": "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?",
     "expect": ["0.05", "5 cents"]},
    {"q": "A fence is 30 metres long with a post every 5 metres, including both ends. How many posts are there?",
     "expect": ["7"]},
    {"q": "A meeting needs 90 minutes. Free slots are 09:00–10:00 and 10:30–11:30. Which slots can fit it?",
     "expect": ["none", "no slot", "neither", "no free slot", "cannot"]},
]


MULTI = [
    {"q": "How long is a train ride from 14:30 to 18:05? Also, what is 17% of 250?",
     "expect_all": [["3 hours 35", "3 hours and 35", "3h 35", "215 minutes"], ["42.5"]]},
    {"q": "x + y = 10 and x - y = 2. Find x and y.", "expect_all": [["x = 6", "x=6"], ["y = 4", "y=4"]]},
    {"q": "Alice has 3 red apples and twice as many green. How many green does she have, and how many apples in total?",
     "expect_all": [["6"], ["9"]]},
]

NOT_A_PROBLEM = [
    {"q": "Hi! Can you write me a short poem about the sea?"},
]


def is_correct(answer: str, expect: list[str]) -> bool:
    text = " ".join(answer.lower().split())
    return any(e in text for e in expect)


def all_correct(answer: str, expect_all: list[list[str]]) -> bool:
    return all(is_correct(answer, options) for options in expect_all)
