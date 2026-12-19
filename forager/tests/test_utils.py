import io
import os
import pandas as pd
import pytest
from forager.utils import *

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))

# A small vocabulary with a multi-word entry, a hyphenated entry (like the web data) and UNK.
VOCAB = ['cat', 'dog', 'zebra', 'polar bear', 'dik-dik', 'mouse', 'moose', 'hen', 'UNK']
FREQS = [4.0, 4.2, 3.0, 3.5, 2.0, 3.8, 3.4, 3.3, 0.0001]


@pytest.fixture
def small_vocab(tmp_path, monkeypatch):
    folder = tmp_path / 'data' / 'lexical_data'
    folder.mkdir(parents=True)
    pd.DataFrame({'word': VOCAB, 'logct': FREQS}).to_csv(folder / 'USE_frequencies.csv', header=False, index=False)
    pd.DataFrame({'vocab': VOCAB}).to_csv(folder / 'vocab.csv', index=False)   # offered as a download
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


def test_with_the_website_lexical_data(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    df, report, data, counts = evaluate("SID,entry\n1,Dik Dik\n1,ring tailed lemur\n1,polarbears\n1,UNK\n", 'exclude')
    assert data == [(1, ['dik-dik', 'ring-tailed lemur', 'polar bear'])]
    assert report['evaluation'].tolist()[-1] == 'EXCLUDE'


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
