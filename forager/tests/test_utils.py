import base64
import io
import json
import os
from zipfile import ZipFile
import numpy as np
import pandas as pd
import pytest
from forager.utils import *

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))

# A small vocabulary with a multi-word entry, a hyphenated entry (like the web data) and UNK.
VOCAB = ['cat', 'dog', 'zebra', 'polar bear', 'dik-dik', 'mouse', 'moose', 'hen', 'UNK']
FREQS = [4.0, 4.2, 3.0, 3.5, 2.0, 3.8, 3.4, 3.3, 0.0001]


@pytest.fixture(autouse=True)
def fresh_lexical_data():
    # the lexical data and known words are cached by their relative path (data/lexical_data), which
    # points at the small vocabulary in some tests and at the website's data in others
    from forager.category import category_terms, known_words
    from run_foraging_web import _lexicon
    caches = [category_terms, known_words, _lexicon]
    for cache in caches:
        cache.cache_clear()
    yield
    for cache in caches:
        cache.cache_clear()


@pytest.fixture
def small_vocab(tmp_path, monkeypatch):
    # a domain folder with only a manifest and the vocabulary (see forager.lexicon)
    folder = tmp_path / 'data' / 'lexical_data' / 'animals'
    folder.mkdir(parents=True)
    pd.DataFrame({'word': VOCAB, 'logct': FREQS}).to_csv(folder / 'frequencies.csv', header=False, index=False)
    manifest = {'domain': 'animals', 'frequencies': 'frequencies.csv',
                'embeddings': {'gte': {'model': 'thenlper/gte-large', 'template': None}}}
    (folder / 'lexicon.json').write_text(json.dumps(manifest))
    monkeypatch.chdir(tmp_path)


def upload(text):
    # the website passes the uploaded file object to pandas; a BytesIO behaves the same way
    return io.BytesIO(text.encode('utf-8'))


def evaluate(text, choice='exclude', **kwargs):
    return evaluate_web_data(upload(text), oov_choice=choice, **kwargs)


# ---------------------------------------------------------------- evaluate_web_data

def test_multiword_hyphens_capitals_spaces_and_punctuation(small_vocab):
    df, report, data, counts = evaluate("SID,entry\n1,CAT\n1, Polar Bear \n1,polarbear\n1,Dik Dik\n1,dikdik\n1,Zebrra!\n")
    assert data == [(1, ['cat', 'polar bear', 'polar bear', 'dik-dik', 'dik-dik', 'zebra'])]
    assert report['evaluation'].tolist() == ['FOUND', 'FOUND', 'REPLACE', 'REPLACE', 'REPLACE', 'REPLACE']
    assert report['match'].tolist() == ['exact', 'exact', 'spacing', 'spacing', 'spacing', 'typo']


def test_empty_rows_and_one_letter_entries_are_marked_on_the_right_rows(small_vocab):
    df, report, data, counts = evaluate("SID,entry\n1,cat\n1,\n,dog\n1,x\n1,dog\n")
    assert report['reason'].tolist() == ['', 'empty', 'empty', 'short', '']
    assert report['evaluation'].tolist() == ['FOUND', 'EXCLUDE', 'EXCLUDE', 'EXCLUDE', 'FOUND']
    assert data == [(1, ['cat', 'dog'])]
    assert df.columns.tolist() == ['SID', 'entry']   # no helper columns in the processed data


def test_repeats_in_a_file_where_every_word_is_found(small_vocab):
    text = "SID,entry\n1,cat\n1,cat\n1,dog\n"
    assert evaluate(text)[2] == [(1, ['cat', 'cat', 'dog'])]
    assert evaluate(text, remove_repeats=True)[2] == [(1, ['cat', 'dog'])]


def test_two_different_unknown_words_in_a_row_stay_separate_with_random(small_vocab):
    df, report, data, counts = evaluate("SID,entry\n1,cat\n1,qwxzy\n1,blorpf\n1,dog\n", 'random', remove_repeats=True)
    assert data == [(1, ['cat', 'UNK', 'UNK', 'dog'])]
    assert counts['unk'] == 2


def test_repeats_across_a_timepoint_boundary_are_not_removed(small_vocab):
    df, report, data, counts = evaluate("SID,timepoint,entry\n1,1,cat\n1,1,dog\n1,2,dog\n1,2,zebra\n", remove_repeats=True)
    assert data == [((1, 1), ['cat', 'dog']), ((1, 2), ['dog', 'zebra'])]


@pytest.mark.parametrize('choice, expected', [
    ('exclude', [(1, ['cat', 'dog']), (2, ['zebra'])]),
    ('truncate', [(1, ['cat']), (2, ['zebra'])]),
    ('random', [(1, ['cat', 'UNK', 'dog']), (2, ['zebra'])]),
])
def test_oov_choices(small_vocab, choice, expected):
    df, report, data, counts = evaluate("SID,entry\n1,cat\n1,qwxzy\n1,dog\n2,zebra\n", choice)
    assert data == expected


def test_equally_close_words_are_not_guessed(small_vocab):
    df, report, data, counts = evaluate("SID,entry\n1,cat\n1,mose\n1,dog\n", 'exclude')
    assert data == [(1, ['cat', 'dog'])]
    assert report['reason'].tolist() == ['', 'ambiguous', '']
    assert report['candidates'].tolist()[1] in ('moose; mouse', 'mouse; moose')
    assert counts['ambiguous'] == 1


def test_removed_repeats_stay_flagged_in_the_evaluation_results(small_vocab):
    df, report, data, counts = evaluate("SID,entry\n1,cat\n1,cat\n1,dog\n", remove_repeats=True)
    assert data == [(1, ['cat', 'dog'])]
    assert len(report) == 3
    assert report['repeat'].tolist() == [False, True, False]
    assert report['evaluation'].tolist() == ['FOUND', 'EXCLUDE', 'FOUND']


def test_unk_in_the_vocabulary_is_never_a_match(small_vocab):
    df, report, data, counts = evaluate("SID,entry\n1,cat\n1,unk\n", 'exclude')
    assert report['evaluation'].tolist() == ['FOUND', 'EXCLUDE']


def test_common_english_words_are_not_turned_into_animals(small_vocab):
    df, report, data, counts = evaluate("SID,entry\n1,cat\n1,then\n", 'exclude')
    assert report['evaluation'].tolist() == ['FOUND', 'EXCLUDE']   # not "hen"


def test_matcher_fixes_replace_removed_errors():
    # optional in the shared matcher; the website passes the fixes of its vocabulary version
    m = VocabMatcher(VOCAB, FREQS, fixes={'dear': 'moose', 'kat': 'cat', 'yeti': 'bigfoot'})
    assert m.match('dear') == ('moose', 'fixed')
    assert m.match('kat') == ('cat', 'fixed')
    assert m.match('yeti') == (None, None)
    assert VocabMatcher(VOCAB, FREQS).match('dear') == (None, None)
    df = pd.DataFrame([(1, 'dear'), (1, 'cat')], columns=['SID', 'entry'])
    _, report, counts = clean_fluency_data(df, m, 'exclude')
    assert report['match'].tolist() == ['fixed', 'exact']
    assert '1 known misspelling(s) or incomplete name(s)' in ' '.join(cleaning_summary(counts, 'exclude'))


def test_with_the_website_lexical_data(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    df, report, data, counts = evaluate("SID,entry\n1,Dik Dik\n1,ring tailed lemur\n1,polarbears\n1,UNK\n", 'exclude')
    assert data == [(1, ['dikdik', 'ringtailed lemur', 'polar bear'])]
    assert report['evaluation'].tolist()[-1] == 'EXCLUDE'


def test_website_cleaning_uses_the_vocab_version_and_the_known_word_rule(monkeypatch):
    # as in the forager CLI: words removed as misspellings are replaced, and known words are not typo-corrected
    monkeypatch.chdir(REPO_ROOT)
    from run_foraging_web import get_evaluation_message
    message, report, df, data = get_evaluation_message(
        upload("SID,entry\n1,dog\n1,dear\n1,kuala\n1,daschund\n1,quokka\n1,dinghy\n"), 'exclude')
    assert data == [(1, ['dog', 'deer', 'koala', 'dachshund', 'quokka'])]
    assert report['match'].tolist()[:5] == ['exact', 'fixed', 'fixed', 'fixed', 'exact']
    assert report['reason'].tolist()[5] == 'oov'           # not "dingo"
    assert evaluate("SID,entry\n1,dinghy\n")[2] == [(1, ['dingo'])]   # without the rule
    assert ("Vocabulary: animals, version 2026-12-21 (4,140 words). "
            "Semantic similarity: cosine of thenlper/gte-large embeddings.") in message


def test_website_lexical_data(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    from run_foraging_web import get_lexical_data, get_vocab_table
    norms, sim, phon, freqs, labels = get_lexical_data()
    assert len(labels) == 4140 and sim.shape == phon.shape == (4140, 4140) and freqs.shape == (4140,)
    assert 'UNK' not in labels and 'kuala' not in labels and 'koala' in labels
    assert get_vocab_table()['vocab'].tolist() == labels
    # the arrays are copies: create_history_variables changes the matrices it gets
    sim[:] = 0
    phon[:] = 0
    assert get_lexical_data()[1].max() > 0 and get_lexical_data()[2].max() > 0


# ---------------------------------------------------------------- get_evaluation_message and the routes

def test_evaluation_message_reports_cleaning(small_vocab):
    from run_foraging_web import get_evaluation_message
    message, report, df, data = get_evaluation_message(
        upload("SID,entry\n1,cat\n1,x\n1,cat\n1,polarbear\n1,qwxzy\n"), 'exclude', remove_repeats=True)
    assert '1 entry(ies) of one character or fewer' in message
    assert '1 consecutive repeat(s)' in message
    assert 'replacements for 1 item(s)' in message
    assert '1 item(s) (1 distinct) are not in our vocabulary' in message
    assert data == [(1, ['cat', 'polar bear'])]


def test_evaluation_message_for_a_clean_file(small_vocab):
    from run_foraging_web import get_evaluation_message
    message, report, df, data = get_evaluation_message(upload("SID,entry\n1,cat\n1,dog\n"), 'exclude')
    assert message.startswith("Congrats! We have found all items")


@pytest.mark.parametrize('text', [
    "participant,answer\n1,cat\n",          # no entry column
    "\x00\x01\x02 not a table",              # not a delimited file
])
def test_malformed_file_returns_the_error_message(small_vocab, text):
    # this used to raise UnboundLocalError, so the user never saw the message
    from run_foraging_web import get_evaluation_message
    message, report, df, data = get_evaluation_message(upload(text), 'exclude')
    assert message.startswith("Error while evaluating data. Please check that your file is properly formatted.")
    assert report.empty and df.empty and data == []


def test_routes_handle_a_malformed_file(small_vocab):
    from application import application
    client = application.test_client()

    response = client.post('/evaluate-data', data={
        'filename': (upload("participant,answer\n1,cat\n"), 'bad.csv'), 'selected-oov': 'exclude'},
        content_type='multipart/form-data')
    assert response.status_code == 200
    assert response.get_json()['message'].startswith("Error while evaluating data")

    response = client.post('/run-model', data={
        'filename': (upload("participant,answer\n1,cat\n"), 'bad.csv'), 'selected-oov': 'exclude',
        'selected-switch': 'simdrop'}, content_type='multipart/form-data')
    assert response.status_code == 400


def test_evaluate_route_passes_remove_repeats(small_vocab):
    from application import application
    client = application.test_client()
    response = client.post('/evaluate-data', data={
        'filename': (upload("SID,entry\n1,cat\n1,cat\n"), 'f.csv'), 'selected-oov': 'exclude',
        'remove-repeats': 'true'}, content_type='multipart/form-data')
    assert 'We removed 1 consecutive repeat(s)' in response.get_json()['message']


def test_run_info_in_the_zip_files(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    from application import application
    client = application.test_client()

    response = client.post('/evaluate-data', data={
        'filename': (upload("SID,entry\n1,cat\n1,dog\n"), 'f.csv'), 'selected-oov': 'exclude'},
        content_type='multipart/form-data')
    with ZipFile(io.BytesIO(base64.b64decode(response.get_json()['zipContent']))) as zf:
        info = json.loads(zf.read('run_info.json'))
        vocab = pd.read_csv(zf.open('forager_vocab.csv'))
    assert info['pipeline'] == 'evaluate_data' and info['data_file'] == 'f.csv'
    assert info['embeddings'] == 'gte' and info['embedding_model'] == 'thenlper/gte-large'
    assert info['vocab_version'] == '2026-12-21' and info['vocab_size'] == 4140 == len(vocab)
    assert info['known_word_rule'] is True and info['vocab_mode'] == 'base' and info['unk_added'] is False
    assert vocab.columns.tolist() == ['vocab', 'source']

    response = client.post('/run-model', data={
        'filename': (upload("SID,entry\n1,cat\n1,qwxzy\n1,dog\n"), 'g.csv'), 'selected-oov': 'random',
        'selected-switch': 'delta', 'param-mode': 'specific', 'param-rise': '0.5', 'param-fall': '0.25'},
        content_type='multipart/form-data')
    assert response.status_code == 200
    with ZipFile(io.BytesIO(response.data)) as zf:
        info = json.loads(zf.read('run_info.json'))
    assert info['pipeline'] == 'switches' and info['switch'] == 'delta' and info['oov_choice'] == 'random'
    assert info['param_mode'] == 'specific' and info['param_values'] == {'rise': 0.5, 'fall': 0.25}
    assert info['unk_added'] is True


# ---------------------------------------------------------------- response times

def test_cumulative_times_per_list_in_seconds():
    df = pd.DataFrame({'SID': [1, 1, 1, 2, 2], 'entry': ['a', 'b', 'c', 'd', 'e'],
                       'time': [1000, 2000, 500, 300, 'n/a']})
    assert cumulative_times(df, 'cumulative', 'ms').tolist()[:4] == [1.0, 2.0, 0.5, 0.3]
    assert np.isnan(cumulative_times(df, 'cumulative', 'ms').iloc[4])   # not a number
    irt = cumulative_times(df, 'irt', 's')
    assert irt.tolist()[:4] == [1000, 3000, 3500, 300]   # restarts for each list
    assert np.isnan(irt.iloc[4])
    with pytest.raises(ValueError):
        cumulative_times(df, 'total', 's')


def test_cumulative_irt_times_are_computed_per_timepoint_and_keep_the_index():
    df = pd.DataFrame({'SID': [1, 1, 1, 1], 'timepoint': [1, 1, 2, 2], 'entry': ['a', 'b', 'c', 'd'],
                       'time': [1.0, 2.0, 3.0, 4.0]}, index=[10, 11, 12, 13])
    times = cumulative_times(df, 'irt', 's')
    assert times.index.tolist() == [10, 11, 12, 13]
    assert times.tolist() == [1.0, 3.0, 3.0, 7.0]


def test_check_times():
    assert check_times([1.0, 2.5, 4.0]) is None
    assert check_times([1.0, np.nan, 4.0]) == 'missing'
    assert check_times([1.0, 3.0, 2.0]) == 'decreasing'
    assert check_times([1.0, 1.0, 2.0]) == 'tied'


def test_timing_summary_names_the_lists_with_unusable_times():
    data = [(1, ['cat', 'dog'], [1.0, 2.0]), (2, ['cat', 'dog'], [1.0, np.nan]),
            ((3, 1), ['cat', 'dog'], [2.0, 2.0]), ((3, 2), ['cat', 'dog'], [2.0, 1.0]), (4, ['cat'])]
    lines = timing_summary(data)
    assert len(lines) == 3
    assert lines[0].startswith("1 list(s) have missing or non-numeric times: 2.")
    assert lines[1].startswith("1 list(s) have a time earlier than the one before it: 3 (timepoint 2).")
    assert lines[2].startswith("1 list(s) have two or more items with the same time: 3 (timepoint 1).")
    assert timing_summary(data[:1]) == []


def test_irt_times_of_removed_rows_still_count(small_vocab):
    df, report, data, counts = evaluate("SID,entry,time\n1,cat,1\n1,qwxzy,2\n1,dog,3\n", time_type='irt')
    assert data == [(1, ['cat', 'dog'], [1.0, 6.0])]   # the removed item's 2 s still count
    assert df['time'].tolist() == [1, 3]   # the processed data keeps the times as given


def test_evaluation_message_reports_unusable_times(small_vocab):
    from run_foraging_web import get_evaluation_message
    message, report, df, data = get_evaluation_message(upload("SID,entry,time\n1,cat,1\n1,dog,1\n2,cat,\n2,dog,\n"))
    assert "1 list(s) have missing or non-numeric times: 2." in message
    assert "1 list(s) have two or more items with the same time: 1." in message


TIMES_FILE = "ID\titem\tTime\n" + "".join("51\t{}\t{}\n".format(w, t) for w, t in zip(
    ['cat', 'dog', 'mouse', 'zebra', 'goat', 'hen'], ['1', '1', '2', '', '', ''])) + \
    "".join("71\t{}\t\n".format(w) for w in ['cat', 'dog', 'mouse', 'zebra'])


@pytest.mark.parametrize('switch', ['slope_difference', 'pei'])
def test_run_model_with_unusable_times(monkeypatch, switch):
    # the lists have missing and tied times, like data/fluency_lists/test-file.txt
    monkeypatch.chdir(REPO_ROOT)
    from application import application
    response = application.test_client().post('/run-model', data={
        'filename': (upload(TIMES_FILE), 'times.txt'), 'selected-oov': 'exclude', 'selected-switch': switch},
        content_type='multipart/form-data')
    assert response.status_code == 200
    with ZipFile(io.BytesIO(response.data)) as zf:
        switches = pd.read_csv(zf.open('switch_results.csv'))
    timing = switches[switches['Switch_Method'].str.match('slope_difference|pei')]
    assert len(timing) > 0 and (timing['Switch_Value'] == 2).all()


def test_run_model_error_messages(small_vocab, monkeypatch):
    import application as app
    client = app.application.test_client()

    def post(text):
        return client.post('/run-model', data={'filename': (upload(text), 'f.csv'), 'selected-oov': 'exclude',
                                               'selected-switch': 'simdrop'}, content_type='multipart/form-data')

    response = post("SID,entry\n1,qwxzy\n")
    assert response.status_code == 400
    assert response.get_json()['error'] == "No items are left in your data after evaluation, so there is nothing to analyze."

    def fail(*args, **kwargs):
        raise RuntimeError("boom")
    monkeypatch.setattr(app, 'run_switch', fail)
    response = post("SID,entry\n1,cat\n1,dog\n")
    assert response.status_code == 500
    assert response.get_json()['error'].startswith("Sorry! forager could not process your file")


# ---------------------------------------------------------------- method grids and 'all'

GRID_FILE = "SID,entry,time\n" + "".join("1,{},{}\n".format(w, t) for w, t in zip(
    ['cat', 'dog', 'mouse', 'zebra', 'goat', 'hen'], [1.0, 2.5, 3.0, 5.5, 6.0, 9.0]))


def run_switch_names(switch, param_mode='grid', param_values=None):
    from run_foraging_web import run_switch
    df, report, data, counts = evaluate(GRID_FILE)
    switch_results, lexical_results = run_switch(data, switch, param_mode, param_values)
    return switch_results['Switch_Method'].unique().tolist()


def test_pei_grid_of_the_website(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    names = run_switch_names('pei')
    expected = ["pei_alpha={}_beta={}_prior={}".format(a, b, p / 10)
                for a in (0.0, 0.3, 0.7, 1.0) for b in (0.0, 0.3, 0.7, 1.0) for p in range(1, 10)]
    assert names == expected   # 144 combinations, named like the CLI's
    assert len(run_switch_names('multimodal')) == 11   # the multimodal alpha grid is unchanged


def test_pei_specific_values_replace_the_pei_grid(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    names = run_switch_names('pei', 'specific', {'alpha': 0.8, 'beta': 0.5, 'prior': 0.5})
    assert names == ["pei_alpha=0.8_beta=0.5_prior=0.5"]


def test_all_methods_are_not_run_on_the_website(small_vocab):
    from application import application
    response = application.test_client().post('/run-model', data={
        'filename': (upload("SID,entry\n1,cat\n1,dog\n"), 'f.csv'), 'selected-oov': 'exclude',
        'selected-switch': 'all'}, content_type='multipart/form-data')
    assert response.status_code == 400
    assert response.get_json()['error'].startswith("Running all methods at once is only available in the forager command-line tool")
