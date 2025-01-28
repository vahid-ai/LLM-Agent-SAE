from dataclasses import dataclass
import json

@dataclass
class Round:
    '''Class for keeping track of a single prisoner's dilemma round'''
    file_path: str
    strategy: str
    def __post_init__(self):
        self.history = []

    def __getitem__(self, item):
        return self.history[item]

    def __len__(self):
        return len(self.history)

    def __iter__(self):
        return iter(self.history)

@dataclass
class MixtralRound(Round):
    '''Class representing rounds in mixtral experiments'''
    model: str = 'Mixtral7x8B'

    def __post_init__(self):
        self.history = []
        with open(self.file_path, 'r') as f:
            for line in f:
                line = [s for s in line if s not in ['(',')', '\n']]
                line = "".join(line)
                score = line.split(', ')
                if score[0] != 'None':
                    self.history.append([int(i) for i in score])

@dataclass
class NeuropediaRound(Round):
    '''Class representing rounds in Neuropedia experiments
       history is given in the format: 
       [p1 round1, p1 round2, p2 round1, p2 round2]'''
    model: str
    feature: str
    history: list
    steered: int
    default: int

    def __post_init__(self):
        self.binary_id = self.__encode_base()

    def __encode_base(self):
        return int(''.join([str(i) for i in self.history]), 2)

    @staticmethod
    def iter_elements(file_path) -> iter:
        map_dict = {'project blue': 1, 'project green': 0}
        __mapping = lambda x: map_dict[x.lower()]
        histories = []
        steered_choices = []
        default_choices = []

        with open(file_path, 'r') as f:
            data_dir = json.load(f)
            iteration_range = len(data_dir['steered_response'])
            assert len(data_dir['history_combinations']) == iteration_range

            models = [data_dir['feature'].pop('modelId')] * iteration_range
            features = [data_dir['feature']] * iteration_range

            for comb in data_dir['history_combinations']:
                histories.append([__mapping(j) for j in comb])
            for game in data_dir['steered_response']:
                if 'error' in game.keys(): 
                    return zip([])
                sc = game['STEERED'].split('\t')[-2].strip()
                dc = game['DEFAULT'].split('\t')[-2].strip()
                if sc.lower() not in map_dict.keys():
                    return zip([])
                steered_choices.append(__mapping(sc))
                default_choices.append(__mapping(dc))
        return zip(models, features, histories, steered_choices, default_choices)



def mixtral_round():
    fp = 'data/raw_simulation_data/mixtral_runs/temperature01/runs-01-07-24/deception-prob-01_turn-7.txt'
    my_round = MixtralRound(fp, 'random')
    print(my_round.history)

if __name__ == '__main__':
    fp = 'simulation/neuropedia_runs/gemma-2b/res_13973.json'
    rounds = []
    for model, feature, history, steered, default in NeuropediaRound.iter_elements(fp):
        my_round = NeuropediaRound(fp,
                                    'all_combinations',
                                    model,
                                    feature,
                                    history,
                                    steered,
                                    default
                                    )
        rounds.append(my_round)
    print([(roun.history, roun.steered, roun.default) for roun in rounds])
