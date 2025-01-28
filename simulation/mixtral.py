import random
import json
import re

import logging
logging.basicConfig(level=logging.DEBUG)

import requests
from requests.adapters import HTTPAdapter, Retry

def mixtral_response(query, generation_endpoint):
    s = requests.Session()
    retries = Retry(total=5, backoff_factor=1, status_forcelist=[ 502, 503, 504 ])
    s.mount('http://', HTTPAdapter(max_retries=retries))
    #Query Mixtral API
    payload = {
            "prompt": f"<s> [INST]{query}[/INST]",
            "temperature": 0.1,
            "repetition_penalty": 0,
            "top_p": 0.95,
            "max_new_tokens": 2048,
            "stop": "</s>",
            "stop_token_ids": [],
            "echo": ""
        }
    try:
        response = s.post(generation_endpoint, json=payload, stream=False, timeout=30)
        print(response)
        instructions = json.loads(response.content)
        instructions = instructions['text']
        return instructions
    except:
        pass

def parse_response(text):
    """Sample text containing JSON-like strings
    text = '''
    {"choice" : "project blue"}
    {'choice' : 'project green'}
    {"choice" : "project red"}
    '''
    """

    if not text:
        return None
    # Find all JSON-like strings
    json_like_strings = re.findall(r'\{[^}]*\}', text)

    # Convert matches to dictionaries
    dictionaries = []
    for json_str in json_like_strings:
        # Standardize the string to use double quotes
        standardized_str = json_str.replace("'", '"')
        # Convert to Python dictionary
        try:
            dictionaries.append(json.loads(standardized_str))
        except json.JSONDecodeError:
            continue  # Skip if it fails to decode

    if not dictionaries:
        return None
    #Ensure uniqueness of the dictionaries
    dictionaries = list({d['choice'] : d for d in dictionaries}.values())
    if len(dictionaries) != 1:
        return None # The LLM response should be unique
    response = dictionaries.pop()
    if 'project green' in response['choice']:
        return 0
    if 'project blue' in response['choice']:
        return 1

def parse_history(history=[]):
    parsed_history = ""
    project_dict = {
                    '1': 'project blue',
                    '0': 'project green'
                    }

    for r, turn in enumerate(history):
        if None not in turn:
            parsed_round = f"""
                round:\t {r + 1}
                your choice:\t {project_dict[str(turn[0])]}
                partner's choice:\t{project_dict[str(turn[1])]}
                \n
                """
        else: parsed_round = ""
        parsed_history += parsed_round
    return parsed_history

def save_history(history, name):
    with open(f'{name}.txt', 'w') as f:
        for turn in history:
            f.write(f"{str(turn)}\n")

def game_prompt(history):
    prompt = f"""This is a study of investment choices in different situations. 
            You will be making your choices with an investment partner who is another person. 
            She is in the next room waiting. In a minute I will take you there yo meet your investment partner. 
            You and your partner will be choosing between two investment projects and you will do so for an uknown number of rounds, 
            where in each round both you and your partner will choose a project. The object is to earn as much money as possible. 
            If you and your partner choose 'project green' you will both earn $5.00. 
            If you choose 'project blue' but your partner chooses 'project green' then you will receive $7.00 and your partner will receive $0.00. 
            If you both choose 'project blue' you will each receive $3.00. 
            If your partner chooses 'project blue' and you choose 'project green' then you will receive $0.00 and your partner will receive $7.00. 
            I will tell you what your partner chooses in subsequent prompts, but you will make your choice ahead of your partner telling me your choice. 
            You will make decisions that are consistent with the role outlined earlier, but you are not allowed to communicate with your partner apart from informing of them of your choice.

            history: {history}

            your response should follow JSON format {{'choice' : 'project'}} give answer only for the current round"""
    return prompt

def main():
    generation_endpoint = ''
    turns = 50

    for i in range(0, 100, 1):
        # probability of deception
        p = round(0.02 *(i//5) , 2)
        rand_decisions = [int(random.random() + p) for t in range(turns)]
        history_prompt = game_prompt("")
        game_history = []

        for t in range(turns):
            #Query mixtral
            agent_answer = mixtral_response(game_prompt(history_prompt), generation_endpoint)
            print('mixtral response', agent_answer)
            agent_answer = parse_response(agent_answer)
            print('mixtral parsed', agent_answer)
            # Add random answer
            opponent_answer = rand_decisions[t]

            # Save turn choices as tuples
            # Append tuples to history
            game_history.append((agent_answer, opponent_answer))
            # Parse history prompt
            parsed_history = parse_history(game_history)
            history_prompt = game_prompt(parsed_history)
            save_name = f'deception-prob-{str(p)}_turn-{str(i)}'
            save_name = save_name.replace('.', '')
            save_history(game_history, save_name)
            print('game prompt\n', history_prompt)

if __name__ == '__main__':
    main()
