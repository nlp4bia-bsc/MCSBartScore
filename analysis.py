# %%
from utils import *
from copy import deepcopy
from tqdm import trange
from tqdm import tqdm


class SUMStat:
    """ A class used to get stats of SUM trained data """

    def __init__(self, path):
        self.path = path
        self.data = read_pickle(path)
        self.sample_id = list(self.data.keys())[0]
        self.sample_sys = list(self.data[self.sample_id]['sys_summs'].keys())[0]
        self._metrics = list(self.data[self.sample_id]['sys_summs'][self.sample_sys]['scores'].keys())
        self._auto_metrics = [x for x in self.metrics if x not in self.human_metrics]

    def save_data(self, path=None):
        if path is None:
            path = self.path
        save_pickle(self.data, path)

    def evaluate_summary(self, human_metric, auto_metrics=None, table=None):
        """ Evaluate summaries. Conduct summary-level correlations w.r.t each document """
        assert human_metric in self.human_metrics
        if auto_metrics is None:
            auto_metrics = self.auto_metrics
        print(f'Human metric: {human_metric}')
        headers = ['metric', 'spearman', 'kendalltau']
        metric_with_corr = []
        for metric in auto_metrics:
            correlations = []
            for doc_id in self.data:
                target_scores = []
                prediction_scores = []

                sys_summs = self.data[doc_id]['sys_summs']
                for sys_name in sys_summs:
                    prediction_scores.append(sys_summs[sys_name]['scores'][metric])
                    target_scores.append(sys_summs[sys_name]['scores'][human_metric])
                if len(set(prediction_scores)) == 1 or len(set(target_scores)) == 1:
                    continue
                correlations.append([spearmanr(target_scores, prediction_scores)[0],
                                     kendalltau(target_scores, prediction_scores)[0]])
            corr_mat = np.array(correlations)
            spearman, ktau = np.mean(corr_mat[:, 0]), np.mean(corr_mat[:, 1])
            metric_with_corr.append([metric, spearman, ktau])
        sorted_metric_with_corr = sorted(metric_with_corr, key=lambda x: x[1], reverse=True)
        if table is not None:
            file = open(table, 'w')
            for each in sorted_metric_with_corr:
                print(f'{each[0]}\t{each[1]}\t{each[2]}', file=file)
            file.flush()
        print(tabulate(sorted_metric_with_corr, headers=headers, tablefmt='simple'))

    def get_fact_pearson(self, auto_metrics=None):
        assert 'QAGS' in self.path
        headers = ['metric', 'pearson']
        metric_with_corr = []
        if auto_metrics is None:
            auto_metrics = self.auto_metrics
        for metric in auto_metrics:
            human_scores = []
            metric_scores = []
            for doc_id in self.data:
                human_scores.append(self.data[doc_id]['sys_summs'][0]['scores']['fact'])
                metric_scores.append(self.data[doc_id]['sys_summs'][0]['scores'][metric])
            pearson, _ = pearsonr(human_scores, metric_scores)
            metric_with_corr.append([metric, pearson])
        metric_with_corr = sorted(metric_with_corr, key=lambda x: x[1], reverse=True)
        print(tabulate(metric_with_corr, headers=headers, tablefmt='simple'))

    def fact_pearson_sig_test(self, metric_list):
        for m in metric_list:
            assert m in self.auto_metrics
        comp_tab = np.zeros((len(metric_list), len(metric_list)), dtype=int)
        for i in range(len(metric_list)):  # row
            for j in range(i + 1, len(metric_list)):  # col
                m1 = metric_list[i]
                m2 = metric_list[j]
                # Test if m1 is significant better than m2
                out = self.fact_pearson_sig_test_two(m1, m2)
                if out == 1:
                    comp_tab[j][i] = 1
                elif out == -1:
                    comp_tab[i][j] = 1
                else:
                    pass
        result = comp_tab.sum(axis=1)
        best_metrics = []
        for i in range(len(result)):
            if result[i] == 0:
                best_metrics.append(metric_list[i])
        print(f'Best metrics are: {best_metrics}')

    def fact_pearson_sig_test_two(self, m1, m2):
        assert 'QAGS' in self.path
        random.seed(666)
        doc_ids = list(self.data.keys())
        better = 0
        for i in trange(1000):
            random.shuffle(doc_ids)
            sub_ids = doc_ids[:int(0.8 * len(doc_ids))]
            m1_scores, m2_scores, human_scores = [], [], []

            for doc_id in sub_ids:
                human_scores.append(self.data[doc_id]['sys_summs'][0]['scores']['fact'])
                m1_scores.append(self.data[doc_id]['sys_summs'][0]['scores'][m1])
                m2_scores.append(self.data[doc_id]['sys_summs'][0]['scores'][m2])
            pearson_m1, _ = pearsonr(human_scores, m1_scores)
            pearson_m2, _ = pearsonr(human_scores, m2_scores)
            if pearson_m1 > pearson_m2:
                better += 1
        if better > 950:
            return 1
        elif better < 50:
            return -1
        else:
            return 0

    def get_fact_acc(self, auto_metrics=None):
        """ Used for the Rank19 dataset. """
        assert 'Rank' in self.path
        headers = ['metric', 'acc']
        metric_with_acc = []
        if auto_metrics is None:
            auto_metrics = self.auto_metrics
        for metric in auto_metrics:
            correct = 0
            for doc_id in self.data:
                if self.data[doc_id]['sys_summs']['correct']['scores'][metric] > \
                        self.data[doc_id]['sys_summs']['incorrect']['scores'][metric]:
                    correct += 1
            metric_with_acc.append([metric, correct / len(self.data)])
        metric_with_acc = sorted(metric_with_acc, key=lambda x: x[1], reverse=True)
        print(tabulate(metric_with_acc, headers=headers, tablefmt='simple'))

    def fact_acc_sig_test(self, metric_list):
        for m in metric_list:
            assert m in self.auto_metrics
        comp_tab = np.zeros((len(metric_list), len(metric_list)), dtype=int)
        for i in range(len(metric_list)):  # row
            for j in range(i + 1, len(metric_list)):  # col
                m1 = metric_list[i]
                m2 = metric_list[j]
                # Test if m1 is significant better than m2
                out = self.fact_acc_sig_test_two(m1, m2)
                if out == 1:
                    comp_tab[j][i] = 1
                elif out == -1:
                    comp_tab[i][j] = 1
                else:
                    pass
        result = comp_tab.sum(axis=1)
        best_metrics = []
        for i in range(len(result)):
            if result[i] == 0:
                best_metrics.append(metric_list[i])
        print(f'Best metrics are: {best_metrics}')

    def fact_acc_sig_test_two(self, m1, m2):
        """ Return 1 if m1 significant better than m2, or -1 if m1 significant worse than m2
            or 0 if cannot decide.
        """
        assert 'Rank' in self.path
        random.seed(666)
        doc_ids = list(self.data.keys())
        better = 0
        for i in trange(1000):
            random.shuffle(doc_ids)
            sub_ids = doc_ids[:int(0.8 * len(doc_ids))]
            m1_correct = 0
            m2_correct = 0
            for doc_id in sub_ids:
                if self.data[doc_id]['sys_summs']['correct']['scores'][m1] > \
                        self.data[doc_id]['sys_summs']['incorrect']['scores'][m1]:
                    m1_correct += 1
                if self.data[doc_id]['sys_summs']['correct']['scores'][m2] > \
                        self.data[doc_id]['sys_summs']['incorrect']['scores'][m2]:
                    m2_correct += 1
            if m1_correct > m2_correct:
                better += 1
        if better > 950:
            return 1
        elif better < 50:
            return -1
        else:
            return 0

    def sig_test(self, metric_list, human_metric):
        """ Comparisons between all pairs of metrics. Using Spearman correlation. """
        for m in metric_list:
            assert m in self.auto_metrics
        comp_tab = np.zeros((len(metric_list), len(metric_list)), dtype=int)
        for i in range(len(metric_list)):  # row
            for j in range(i + 1, len(metric_list)):  # col
                m1 = metric_list[i]
                m2 = metric_list[j]
                # Test if m1 is significant better than m2
                out = self.sig_test_two(m1, m2, human_metric)
                if out == 1:
                    comp_tab[j][i] = 1
                elif out == -1:
                    comp_tab[i][j] = 1
                else:
                    pass
        result = comp_tab.sum(axis=1)
        best_metrics = []
        for i in range(len(result)):
            if result[i] == 0:
                best_metrics.append(metric_list[i])
        print(f'Best metrics are: {best_metrics}')

    def sig_test_two(self, m1, m2, human_metric):
        """ Comparisons between a pair of metrics. Using Spearman correlation.
            Test if m1 is significant better than m2. return 1 if m1 is better,
            return -1 if m2 is better, otherwise return 0
        """
        assert (not 'Rank' in self.path) and (not 'QAGS' in self.path)
        random.seed(666)
        doc_ids = list(self.data.keys())
        better = 0
        for i in trange(1000):
            random.shuffle(doc_ids)
            sub_ids = doc_ids[:int(0.8 * len(doc_ids))]
            corr1, corr2 = [], []
            for doc_id in sub_ids:
                target, pred1, pred2 = [], [], []
                sys_summs = self.data[doc_id]['sys_summs']
                for sys_name in sys_summs:
                    pred1.append(sys_summs[sys_name]['scores'][m1])
                    pred2.append(sys_summs[sys_name]['scores'][m2])
                    target.append(sys_summs[sys_name]['scores'][human_metric])
                if len(set(pred1)) == 1 or len(set(pred2)) == 1 or len(set(target)) == 1:
                    continue
                corr1.append(spearmanr(target, pred1)[0])
                corr2.append(spearmanr(target, pred2)[0])

            corr1 = np.mean(corr1)
            corr2 = np.mean(corr2)
            if corr1 > corr2:
                better += 1
        if better > 950:
            return 1
        elif better < 50:
            return -1
        else:
            return 0

    def combine_prompt(self):
        """ Take the average of all prompted results for a single prediction.
            We consider encoder-based prompts and decoder-based prompts separately.
        """

        def get_keys(s):
            """ Get the first key and second key in MAP """
            k1, k2 = None, None
            if s.startswith('bart_score_cnn'):
                k1 = 'bart_score_cnn'
            elif s.startswith('bart_score_para'):
                k1 = 'bart_score_para'
            else:
                k1 = 'bart_score'
            if 'src' in s:
                if '_en_' in s:
                    k2 = 'src_hypo_en'
                else:
                    k2 = 'src_hypo_de'
            if 'hypo_ref' in s:
                if '_en_' in s:
                    k2 = 'hypo_ref_en'
                else:
                    k2 = 'hypo_ref_de'
            if 'ref_hypo' in s:
                if '_en_' in s:
                    k2 = 'ref_hypo_en'
                else:
                    k2 = 'ref_hypo_de'
            if 'avg_f' in s:
                if '_en_' in s:
                    k2 = 'avg_f_en'
                else:
                    k2 = 'avg_f_de'
            if 'harm_f' in s:
                if '_en_' in s:
                    k2 = 'harm_f_en'
                else:
                    k2 = 'harm_f_de'
            return k1, k2

        for doc_id in self.data:
            sys_summs = self.data[doc_id]['sys_summs']
            for sys_name in sys_summs:
                types = {
                    'src_hypo_en': [],
                    'src_hypo_de': [],
                    'ref_hypo_en': [],
                    'ref_hypo_de': [],
                    'hypo_ref_en': [],
                    'hypo_ref_de': [],
                    'avg_f_en': [],
                    'avg_f_de': [],
                    'harm_f_en': [],
                    'harm_f_de': []
                }
                MAP = {
                    'bart_score': deepcopy(types),
                    'bart_score_cnn': deepcopy(types),
                    'bart_score_para': deepcopy(types)
                }
                scores = sys_summs[sys_name]['scores']
                for k in scores:
                    if '_en_' in k or '_de_' in k:
                        k1, k2 = get_keys(k)
                        MAP[k1][k2].append(scores[k])
                for k, v in MAP.items():
                    for kk, vv in v.items():
                        if len(vv) == 0:
                            continue
                        new_m = k + '_' + kk
                        if new_m not in self.auto_metrics:
                            print(f'new_metric: {new_m}')
                            self._metrics.append(new_m)
                            self._auto_metrics.append(new_m)
                        self.data[doc_id]['sys_summs'][sys_name]['scores'][new_m] = sum(vv) / len(vv)

    @property
    def auto_metrics(self):
        return self._auto_metrics

    @property
    def metrics(self):
        return self._metrics

    @property
    def human_metrics(self):
        """ All available human metrics. """
        if 'REALSumm' in self.path:
            return ['litepyramid_recall']
        if 'SummEval' in self.path:
            return ['coherence', 'consistency', 'fluency', 'relevance']
        if 'Newsroom' in self.path:
            return ['coherence', 'fluency', 'informativeness', 'relevance']
        if 'Rank19' in self.path or 'QAGS' in self.path:
            return ['fact']



