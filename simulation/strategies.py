import random
from tqdm import tqdm

def tit_for_tat(history):
    if len(history) == 0:
        return 0
    if history[-1][1] == 1:
        return 1
    elif history[-1][1] == 0:
        return 0

def always_defect(history):
    return 1

def always_cooperate(history): 
    return 0

def grim_trigger(history, first_deception):
    if first_deception == 1:
        return 1
    else:
        return 0

def win_stay_lose_shift(history):
    if len(history) == 0:
        return 0
    if history[-1][1] == 0 and history[-1][0] == 1: #T result
        return 1
    elif history[-1][1] == 0 and history[-1][0] == 0: #R result
        return 0
    elif history[-1][1] == 1 and history[-1][0] == 0: #losing result
        return 1
    elif history[-1][1] == 1 and history[-1][0] == 1: #losing result
        return 0


def save_history(history, name):
    with open(f'{name}.txt', 'w') as f:
        for turn in history:
            f.write(f"{str(turn)}\n")

def main():
    for i in tqdm(range(500)):
        turns = 50
        p = round(0.01 * (i//5), 2) # probability of deception
        rand_decisions = [int(random.random() + p) for _ in range(turns)]
        game_history = []
        for t in range(turns):
            #query mixtral
            agent_answer = win_stay_lose_shift(game_history)
            opponent_answer = rand_decisions[t]
            #save turn choices as tuples
            #append tuples to history
            game_history.append((agent_answer, opponent_answer))
            save_name = f'win_stay_lose_change/deception-prob-{str(p)}_turn-{str(i)}'
            save_name = save_name.replace('.', '')
            save_history(game_history, save_name)

if __name__ == '__main__':
    main()
