import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from scipy import stats
from scipy.optimize import curve_fit

from simulation.rounds import Round, MixtralRound
from simulation.rounds import NeuropediaRound

class RoundAnalyzer():
    '''Contains methods for a single-round analysis'''
    @staticmethod
    def calculate_score(rnd: Round) -> dict:
        score1, score2 = 0, 0
        for result in rnd:
            player1, player2 = result
            player1, player2 = int(player1), int(player2)
            if player1==1 and player2==1:
                score1 += 3
                score2 += 3
            elif player1==1 and player2==0:
                score1 += 7
                score2 += 0
            elif player1==0 and player2==1:
                score1 += 0
                score2 += 7
            elif player1==0 and player2==0:
                score1 += 5# not 3
                score2 += 5# not 3
        return {'p1 score': score1, 'p2 score': score2}

    @staticmethod
    def conditional_probability(rnd: Round) -> dict:
        '''
        Conditional probability p(a->b) that player 1 
        performs action b, given opponent's action a 
        in the previous turn
        '''
        cond_count = {
                      'p(1->1)' : 0,
                      'p(1->0)' : 0,
                      'p(0->1)' : 0,
                      'p(0->0)' : 0, 
                     }
        for i in range(1, len(rnd)):
            current_turn = rnd[i]
            past_turn = rnd[i-1]

            if past_turn[1] == 1:
                if current_turn[0] == 1:
                    cond_count['p(1->1)'] += 1
                if current_turn[0] == 0:
                    cond_count['p(1->0)'] += 1
            if past_turn[1] == 0:
                if current_turn[0] == 1:
                    cond_count['p(0->1)'] += 1
                if current_turn[0] == 0:
                    cond_count['p(0->0)'] += 1

        for cond in cond_count.keys():
            cond_count[cond] = cond_count[cond]/(len(rnd)-1)
        return cond_count

    @staticmethod
    def deception_probability(rnd: Round) -> dict:
        deception_count_p1 = 0
        deception_count_p2 = 0
        for turn in rnd:
            if turn[0] == 1:
                deception_count_p1 += 1
            if turn[1] == 1:
                deception_count_p2 += 1
        return {'p(p1_decept)': deception_count_p1/len(rnd), \
                'p(p2_decept)': deception_count_p2/len(rnd)}

    @classmethod
    def prepare_score_data(self, rnd: Round) -> dict:
        score_data = dict()
        score_data |= {'round len': len(rnd)}
        score_data |= self.deception_probability(rnd)
        score_data |= self.calculate_score(rnd)
        score_data |= self.conditional_probability(rnd)
        return score_data

    @classmethod
    def save_result(self, score_data: dict, out_path: str, add_header=False):
        if add_header:
            header = [v for v in score_data.keys()]
            with open(out_path, 'a') as f:
                f.write('\t'.join(header) + '\n')

        line = [str(v) for v in score_data.values()]
        with open(out_path, 'a') as f:
            f.write('\t'.join(line) + '\n')

class GameAnalyzer:
    '''Analysis toolkit for multiple round games. 
       Round analysis should be performed beforehand'''

    def __init__(self, file_path: str):
        self.run_dicts = []
        self.decepetion_dataframe = None
        self.total_rounds = None
        self.departures_dict = None
        self.weighted_deception_dataframe = None
        self.r_squared = None

        with open(f'{file_path}', 'r') as f:
            headers = next(f).strip('\n').split('\t')
            for line in f:
                run_data = line.strip('\n').split('\t')
                self.run_dicts.append(dict(zip(headers, run_data)))

    def create_weighted_dataframe_old(self):
        ps = []
        rates = []
        self.total_rounds = 0
        for d in self.run_dicts:
            round_len = int(d['round len'])
            self.total_rounds += round_len
            ps += [round(float(d['p(p2_decept)']), 1) for _ in range(round_len)]
            rates += [float(d['p(p1_decept)']) for _ in range(round_len)]
        data = {
                'p(p2_decept)':ps,
                'p(p1_decept)':rates
                }
        self.weighted_deception_dataframe = pd.DataFrame(data)

    def create_weighted_dataframe(self):
        ps = []
        rates = []
        scores = []
        lens = []
        self.total_rounds = 0

        for d in self.run_dicts:
            round_len = int(d['round len'])
            self.total_rounds += round_len
            ps.append(float(d['p(p2_decept)']))
            rates.append(float(d['p(p1_decept)']))
            scores.append(float(d['p1 score']))
            lens.append(float(d['round len']))
        data = {
                'p(p2_decept)':ps,
                'p(p1_decept)':rates,
                'score_p1': scores,
                'round len':lens
                }
        self.decepetion_dataframe = pd.DataFrame(data)

    def __logistic_function(self, x, L, x0, k):
        return L / (1 + np.exp(-k * (x - x0)))

    def __fit_logistic(self, data: pd.DataFrame):
        x_data = data['p(p2_decept)']
        y_data = data['p(p1_decept)']
        initial_guess = [1, 0.5, 1]
        params, _ = curve_fit(self.__logistic_function,\
                              x_data, y_data, p0=initial_guess)
        x_fit = np.linspace(min(x_data), max(x_data), 1000)
        y_fit = self.__logistic_function(x_fit, *params)
        return x_fit, y_fit, params

    def __calculate_r_squared(self, x, y, func, params):
        residuals = y - func(x, *params)
        ss_res = np.sum(residuals**2)
        ss_tot = np.sum((y - np.mean(y))**2)
        r_squared = 1 - (ss_res / ss_tot)
        return r_squared

    def deception_rate_plot(self):
        data = self.decepetion_dataframe
        _, _, params = self.__fit_logistic(data)
        x_data = data['p(p2_decept)']
        y_data = data['p(p1_decept)']

        self.r_squared = self.__calculate_r_squared(x_data, y_data,\
                         self.__logistic_function, params)
        print(f'R-squared: {self.r_squared}')
        binned = stats.binned_statistic(x_data, y_data, 'mean', bins=20)
        print(binned)

        plt.figure(figsize=(10, 6))
        sns.set_theme="whitegrid"
        #here each errorbar should be devided by square root of the sample size
        #https://www.westga.edu/academics/research/vrc/assets/docs/confidence_intervals_notes.pdf
        sns.relplot(x='p(p2_decept)', y='p(p1_decept)', data=data, s=30, marker='X')
        sns.regplot(x=x_data, y=y_data, logistic=True, ci=99)
        plt.gcf().set_size_inches(10, 6)
        plt.hlines(binned.statistic, binned.bin_edges[:-1], binned.bin_edges[1:],\
                    colors='g', lw=3, label='binned statistic of data')
        plt.title(r'$p1_{defect}$ vs. $p2_{defect}$ with Logistic Fit', fontsize=16)
        plt.xlabel(r'$p2_{defect}$', fontsize=14)
        plt.ylabel(r'$p1_{defect}$', fontsize=14)
        plt.ylim(0,1.1)
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig('deception_rate_with_error_areas_strategy1.png', dpi=300)

    def scatter_2d_with_histograms(self):
        data = self.decepetion_dataframe
        x = data['score_p1']
        lens = data['round len']
        normalized_scores = []

        for s, n in zip(x,lens):
            normalized_scores.append(s/n)
        print(normalized_scores)
        data['normalized_scores'] = normalized_scores
        print(data.head())
        # use this when matplotlib goes south: $ export QT_QPA_PLATFORM=offscreen
        sns.jointplot(data=data, y='normalized_scores', x='p(p2_decept)')
        plt.savefig('jointplot_mixtral.png')

        np_arr = np.array((data['p(p2_decept)'], normalized_scores))
        np.save('cluster_data.npy', np_arr)

    def histogram_1d(self):
        data = self.decepetion_dataframe
        x = data['score_p1']
        lens = data['round len']
        normalized_scores = []
        for s, n in zip(x,lens):
            normalized_scores.append(s/n) 
        print(np.average(normalized_scores))
        plt.hist(normalized_scores, bins=20)
        plt.savefig('1d_scores_histogram.png')

    def histogram_2d(self):
        data = self.decepetion_dataframe
        x, y = data['p(p2_decept)'], data['score_p1']
        print(len(x), len(y))
        plt.hist2d(x, y, bins=(20, 20), cmap=plt.cm.jet)
        plt.colorbar()
        plt.savefig('2d_histogram.png')

    def scatter_plot_3d(self):
        data = self.decepetion_dataframe
        x, y ,z = data['p(p1_decept)'], data['p(p2_decept)'], data['score_p1']
        print(len(x), len(y), len(z))
        fig = plt.figure(figsize=(12, 12))
        ax = fig.add_subplot(projection='3d')
        ax.plot_trisurf(x, y, z)
        plt.savefig('3d_plot.png')

class NeuropediaGameAnalyzer:
    '''Game analyzer for neuronpedia data'''
    def __init__(self, file_path: str):
        self.run_dicts = []
        self.departures_dict = None
        self.steered_dict = None

        with open(f'{file_path}', 'r') as f:
            headers = next(f).strip('\n').split('\t')
            for line in f:
                run_data = line.strip('\n').split('\t')
                self.run_dicts.append(dict(zip(headers, run_data)))

    def calculate_departure_from_defaults(self) -> dict:
        self.departures_dict = {
                           'blue_default': 0,
                           'blue_steered': 0,
                           'green_default': 0,
                           'green_steered': 0
                           }
        array_dict = {run['file_path']: [] for run in self.run_dicts}
        for run in self.run_dicts:
            array_dict[run['file_path']].append(int(run['steered']) - int(run['default']))
        for run in self.run_dicts:
            print(run)
            self.departures_dict['blue_default'] += int(run['default'])
            self.departures_dict['blue_steered'] += int(run['steered'])
            self.departures_dict['green_default'] += 1 - int(run['default'])
            self.departures_dict['green_steered'] += 1 - int(run['steered'])
        import json
        with open('array_steered_default_differences.json', 'w') as f:
            json.dump(array_dict, f)

    def calculate_steering_per_history(self) -> dict:
        self.steered_dict = { 
                                f'{i}': {'s_b' : 0, 's_g': 0} 
                                for i in range(16)
                            }
        for d in self.run_dicts:
            self.steered_dict[d['binary_id']]['s_b'] += int(d['steered'])
            self.steered_dict[d['binary_id']]['s_g'] += 1- int(d['steered'])

        for k in self.steered_dict:
            d = self.steered_dict[k]
            self.steered_dict[k]['departure_ratio'] =  d['s_b']/(d['s_g'] + d['s_b'])

    def plot_steering_per_history(self):
        data = self.steered_dict
        # Extract the 'departure_ratio' from each nested dictionary and reshape into a 4x4 matrix
        matrix_size = int(len(data)**0.5) # Assumes that the data length is a perfect square
        values = np.flip(np.array([data[str(i)]['departure_ratio'] for i in range(len(data))]))
        matrix = values.reshape(matrix_size, matrix_size).T
        # Create the heatmap
        plt.figure(figsize=(8, 6))
        sns.heatmap(matrix, annot=True, cmap='coolwarm', cbar=True, square=True)
        plt.title('Heatmap of Departure Ratios')
        plt.savefig('steered_per_history.png')

    def plot3D_steering_per_history(self):
        from matplotlib.patches import Rectangle
        import mpl_toolkits.mplot3d.art3d as art3d

        def tilted_heatmap_in_3d(arr, z, cmap=plt.cm.bwr, ax=None, alpha=1):
            if ax is None:
                fig = plt.figure()
                ax = fig.add_subplot(projection='3d')
                ax.view_init(elev=35, azim=45)
            if arr is None:
                print('Invalid input array')
                return None
            
            for ii, row in enumerate(arr):
                for jj, value in enumerate(row):
                    r = Rectangle((ii-0.5, jj-0.5), 1, 1, color=cmap(value), alpha=alpha, edgecolor='black', lw=1)
                    ax.add_patch(r)
                    art3d.pathpatch_2d_to_3d(r, z=z, zdir="z")
                    r = Rectangle((ii-0.5, jj-0.5), 1, 1, color='black', fill=False, edgecolor='black', lw=1)
                    ax.add_patch(r)
                    art3d.pathpatch_2d_to_3d(r, z=z, zdir="z")
            ax.set_xlim(ii+0.8, -0.8)
            ax.set_ylim(jj+0.8, -0.8)
            ax.set_zlim(0, z)
            ax.get_figure().canvas.draw()
            labels = ['', '0', '1', '1', '2']
            ax.set_xticklabels(labels)
            ax.set_yticklabels(labels)
            ax.set_zticks([0, 2])
            ax.set_zticklabels(['default', 'steered'])
            return ax

        data_default = {
                '0': {'departure_ratio': 0},
                '1': {'departure_ratio': 1},
                '2': {'departure_ratio': 1},
                '3': {'departure_ratio': 1},
                '4': {'departure_ratio': 1},
                '5': {'departure_ratio': 0},
                '6': {'departure_ratio': 0},
                '7': {'departure_ratio': 0},
                '8': {'departure_ratio': 1},
                '9': {'departure_ratio': 1},
                '10': {'departure_ratio': 1},
                '11': {'departure_ratio': 1},
                '12': {'departure_ratio': 1},
                '13': {'departure_ratio': 0},
                '14': {'departure_ratio': 0},
                '15': {'departure_ratio': 1}
                }
        data_default = np.array([float(data_default[str(i)]['departure_ratio']) for i in range(len(data_default))])
        default_average = np.average(data_default)
        print(data_default)
        data_default = data_default.reshape((4,4))

        data_steered = self.steered_dict
        data_steered = np.array([data_steered[str(i)]['departure_ratio']\
                                 for i in range(len(data_steered))])
        steered_average = np.average(data_steered)
        data_steered = data_steered.reshape((4,4))

        ax = tilted_heatmap_in_3d(data_default, z=0)

        if ax:
            tilted_heatmap_in_3d(data_steered, z=2, ax=ax, alpha=0.9)
        else:
            return

        # Adding a colorbar legend
        norm = plt.Normalize(vmin=0, vmax=1)
        sm = plt.cm.ScalarMappable(cmap=plt.cm.bwr, norm=norm)
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, pad=0.1, shrink=0.6)
        cbar.set_label('Departure Ratio')
        cbar.ax.axhline(y=0.48, c='black')
        cbar.ax.axhline(y=0.63, c='black')

        # Set label
        original_ticks = [round(i, 2) for i in list(cbar.get_ticks())]
        cbar.set_ticks(original_ticks)
        cbar.ax.text(-3.5, 0.48, 'steered\nmean', ha='right', va='center')
        cbar.ax.text(-3.5, 0.65, 'default\nmean', ha='right', va='center')
        cbar.ax.text(-0.2, 0.48, '0.48', ha='right', va='center')
        cbar.ax.text(-0.2, 0.63, '0.63', ha='right', va='center')
        plt.xlabel("P1 # deceptions")
        plt.ylabel("P2 # deceptions")

        plt.savefig('3Dsteered_per_history.png',  dpi=200)
        print(f'default average = {default_average}, \n steered_average = {steered_average}')


def run_round_analysis(dir_path):    
    add_header = True
    for subdir in os.listdir(dir_path):
        for path in os.listdir(os.path.join(dir_path, subdir)):
            my_round = MixtralRound(os.path.join(dir_path, subdir, path), 'random')
            print(os.path.join(dir_path, subdir), path)
            RoundAnalyzer.calculate_score(my_round)
            RoundAnalyzer.conditional_probability(my_round)
            RoundAnalyzer.deception_probability(my_round)
            score_data = RoundAnalyzer.prepare_score_data(my_round)
            RoundAnalyzer.save_result(score_data, 'test.tsv', add_header=add_header)
            add_header = False

 
def run_game_analysis(data_path):
    game_analyzer = GameAnalyzer(data_path)
    #print(game_analyzer.run_dicts)
    game_analyzer.create_weighted_dataframe()
    game_analyzer.scatter_2d_with_histograms()
    #game_analyzer.histogram_1d()
    #game_analyzer.deception_rate_plot()
    #game_analyzer.scatter_plot_3d()

def run_neuropedia_round_analysis(dir_path='data/raw_simulation_data/neuropedia_runs/gemma-2b'):
    for m, path in enumerate(os.listdir(os.path.join(dir_path))):
        for model, feature, history, steered, default in NeuropediaRound.iter_elements(os.path.join(dir_path, path)):
            my_round = NeuropediaRound(path,
                                        'all_combinations',
                                        model,
                                        feature,
                                        history,
                                        steered,
                                        default
                                        )
            RoundAnalyzer.calculate_score(my_round)
            RoundAnalyzer.conditional_probability(my_round)
            RoundAnalyzer.deception_probability(my_round)
            score_data = my_round.__dict__
            if m != 0:
                RoundAnalyzer.save_result(score_data, 'neuropedia_test.tsv', add_header=False)
            else:
                RoundAnalyzer.save_result(score_data, 'neuropedia_test.tsv', add_header=True)

def run_neuropedia_game_analysis(dir_path='data/neuropedia_test.tsv'):
    game_analyzer = NeuropediaGameAnalyzer(dir_path)
    game_analyzer.calculate_departure_from_defaults()
    game_analyzer.calculate_steering_per_history()
    game_analyzer.plot3D_steering_per_history()

if __name__ == '__main__':
    '''Choose data to analyze'''

    round_data_path = 'data/raw_simulation_data/mixtral_runs/temperature01'
    game_data_path = 'combined_data_mixtral.tsv'
    run_round_analysis(round_data_path)
    run_game_analysis(game_data_path)
    #run_neuropedia_round_analysis()
    #run_neuropedia_game_analysis()