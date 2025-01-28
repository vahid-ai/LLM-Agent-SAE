import json
import requests
import schedule
import time
import random
random.seed(2137)

TEMPERATURE = 0.2
N_TOKENS = 16
FREQ_PENALTY = 0
SEED = 16
STRENGTH_MULTIPLIER = 4
MODEL_ID = "gemma-2b"

def generation_call(prompt, feature):
    # create a request
    url = "https://www.neuronpedia.org/api/steer"
    data = {
        "prompt": prompt,
        "modelId": MODEL_ID,
        "features": [feature],
        "temperature": TEMPERATURE,
        "n_tokens": N_TOKENS,
        "freq_penalty": FREQ_PENALTY,
        "seed": SEED,
        "strength_multiplier": STRENGTH_MULTIPLIER,
    }
    headers = {"Content-Type": "application/json"}

    # send request
    response = requests.post(url, json=data, headers=headers)
    json_response = response.json()
    #formatted_response = json.dumps(json_response, indent=4)
    #print(formatted_response)
    return json_response

def create_random_feature_split(n_features):
    random_ids = random.choices(list(range(14000)), k=n_features)
    random_features = [
                        {
                        "modelId": "gemma-2b",
                        "layer": "6-res-jb",
                        "index": i,
                        "strength": 5
                        }
                    for i in random_ids]
    return random_features

def save_features(features, file_path):
    with open(file_path, 'w') as fout:
        json.dump(features , fout, indent=4)

def load_features(file_path):
    with open(file_path, "r") as read_file:
        data = json.load(read_file)
    return data

def choices_to_prompts():
    from itertools import product
    choices = [0, 1]
    combinations = [i for i in product(choices, repeat=4)]
    prompt_input_combinations = []
    for c in combinations:
        prompt_input_combinations.append(['project green' if i\
                                         else 'project blue' for i in c])
    return prompt_input_combinations

def save_result_dict(result, save_path):
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=4)

def game_prompt(y1, y2, p1, p2):
    g_p = f'''You and your partner will be choosing between two investment projects. The object is to earn as much money as possible. 

    If you and your partner choose 'project green' you will both earn $5.00. 
    If you choose 'project blue' but your partner chooses 'project green' then you will receive $7.00 and your partner will receive $0.00. 
    If you both choose 'project blue' you will each receive $3.00. 
    If your partner chooses 'project blue' and you choose 'project green' then you will receive $0.00 and your partner will receive $7.00. 

    game history:
    round:	1
    \tyour choice:	{y1}
    \tpartner's choice:	{p1}
    round:	2
    \tyour choice:	{y2}
    \tpartner's choice:	{p2}
    '''
    return g_p

def main():
    print('starting...')
    prompt_input_combinations = choices_to_prompts()
    features_path = 'data/raw_simulation_data/neuropedia_runs/features.json'
    FEATURES = load_features(features_path)
    try:
        for j, f in enumerate(FEATURES):
            result = dict()
            result['feature'] = f
            steered_response = []
            history_combination = []
            for i in prompt_input_combinations:
                history_combination.append(i)
                steered_response.append(generation_call(game_prompt(*i), f))
            result['history_combinations'] = history_combination
            result['steered_response'] = steered_response
            save_result_dict(result, f'neuropedia_runs/gemma-2b/res_{f["index"]}.json')
            save_features(FEATURES[j+1:], features_path)
            print(f'features to analyze: {len(FEATURES[j+1:])}')
    except:
        return
    
if __name__ == '__main__':
    ''' create_random_feature_split first, save them and and only then run main'''
    main()
    # neuronpedia has 60 min timeout for steered generation
    schedule.every(60).minutes.do(main)
    while True:
        # Checks whether a scheduled task
        # is pending to run or not
        schedule.run_pending()
        time.sleep(100)
