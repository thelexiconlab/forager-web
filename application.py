# Routes HTTP requests performed by homepage to appropriate functions and pages.


# Imports
import os, sys
from flask import Flask, render_template, request, send_file, abort,jsonify, session
from io import BytesIO
from zipfile import ZipFile
from run_foraging_web import *
import base64
import json




application = Flask(__name__)
application.config['SECRET_KEY'] = 'XYZ'

# set a global variable for the data_lists that will be used to store the data
# this will be updated once evaluate-data is called



# Change variable notation for angularJS compatibility
jinja_options = application.jinja_options.copy()
jinja_options.update(dict(
    block_start_string='<%',
    block_end_string='%>',
    variable_start_string='%%',
    variable_end_string='%%',
    comment_start_string='<#',
    comment_end_string='#>',
))
application.jinja_options = jinja_options

# Initial homepage
@application.route('/', methods = ['GET', 'POST'])
def index():
    if request.method == 'GET':
        return render_template('index.html')

# Request to evaluate file data. Returns homepage with replacement/truncation results.
# needs to present a new button for people to download the replacements/truncations

@application.route('/evaluate-data', methods=['POST'])
def get_data_evaluation():
    #global data_lists_global  # Declare data_lists as global variable
    
    evaluation_message = "No file uploaded."
    data_results = None
    #global evaluation_compiled_data # Declare evaluation_compiled_data as global variable, so we can combine outputs later
    f = request.files['filename']
    if f:
        user_oov_choice = request.form['selected-oov']
        time_type = request.form.get('time-type', 'cumulative')
        time_units = request.form.get('time-units', 's')
        remove_repeats = request.form.get('remove-repeats', 'false') == 'true'
        evaluation_message, replacement_df, data_df, data_lists_local = get_evaluation_message(f, user_oov_choice, time_type=time_type, time_units=time_units, remove_repeats=remove_repeats)
        forager_vocab = get_vocab_table()
        #evaluation_compiled_data = [replacement_df, data_df, forager_vocab]
        info = run_info('evaluate_data', f.filename, user_oov_choice, remove_repeats, time_type=time_type, time_units=time_units)
        data_results = get_data_results(evaluation_message, replacement_df, data_df, forager_vocab, info)
    else:
        abort(400)
    
    if data_results is None:
        abort(400)
    else:
        #data_lists_global = [(str(idx), words) for idx, words in data_lists_local]
        return data_results

def get_data_results(eval_msg, replacement_df, data_df, vocab, info):

    # Prepare data and run model for selected features
    
    results = {"evaluation_results": replacement_df,
                "processed_data": data_df,
                "forager_vocab": vocab}
    
    # Create a BytesIO buffer to store the zip file content
    zip_stream = BytesIO()
    with ZipFile(zip_stream, 'w') as zf:
        # Write each result as a csv file
        for name, result in results.items():
            filename = name + ".csv"
            zf.writestr(filename, result.to_csv(index=False))
        zf.writestr('run_info.json', json.dumps(info, indent=2) + '\n')

    # Create a base64-encoded version of the zip content
    zip_base64 = base64.b64encode(zip_stream.getvalue()).decode('utf-8')

    # Prepare the response data
    response_data = {
        'message': eval_msg,
        'zipContent': zip_base64
    }

    # Return the response as JSON
    return jsonify(response_data)

# Request to evaluate data. Returns downloadable results if 
# successful and 400 error if not.
@application.route('/run-model', methods=['POST'])
def upload_file():
    results = None

    # Process file
    f = request.files['filename']
    if f:
        time_type = request.form.get('time-type', 'cumulative')
        time_units = request.form.get('time-units', 's')
        remove_repeats = request.form.get('remove-repeats', 'false') == 'true'
        param_mode = request.form.get('param-mode', 'grid')
        param_values = {}
        for key in ('alpha', 'rise', 'fall', 'beta', 'prior'):
            val = request.form.get('param-' + key)
            if val is not None:
                try:
                    param_values[key] = float(val)
                except ValueError:
                    return jsonify({'error': "Parameter '{}' must be a number (got '{}').".format(key, val)}), 400

        if request.form.get('selected-switch') == 'all':
            return jsonify({'error': ALL_METHODS_MESSAGE}), 400
        if 'selected-switch' in request.form:
            # never fall back to default values when specific values are missing or out of range
            param_error = check_param_values(request.form['selected-switch'], param_mode, param_values)
            if param_error is not None:
                return jsonify({'error': param_error}), 400

        if 'selected-sims' in request.form:
            simval = request.form['selected-sims']
            oov_choice = request.form['selected-oov']
            results = get_results(f, simval, oov_choice, time_type=time_type, time_units=time_units,
                                  remove_repeats=remove_repeats)
        elif 'selected-switch' in request.form:
            switch = request.form['selected-switch']
            oov_choice = request.form['selected-oov']
            results = get_results(f, switch, oov_choice, time_type=time_type, time_units=time_units,
                                  param_mode=param_mode, param_values=param_values, remove_repeats=remove_repeats)
        else:
            abort(400)
    else:
        abort(400)
    
    if results is None:
        abort(400)
    else: 
        return results




def evaluation_error(evaluation_message, replacement_df):
    """The 400 response sent when there is nothing to analyze: the file could not be evaluated
    (evaluation_message then explains why) or no items are left after evaluation."""
    if replacement_df.empty:
        message = evaluation_message
    else:
        message = "No items are left in your data after evaluation, so there is nothing to analyze."
    return jsonify({'error': message}), 400


# Compute results files. Returns the zip file of the outputs, or a JSON error message and status code.
def get_results(file, switch, oov_choice, time_type='cumulative', time_units='s', param_mode='grid', param_values=None, remove_repeats=False):

    # Prepare data and run model for selected features
    try:
        if switch != "sims":
            evaluation_message, replacement_df, data_df, data_lists_local = get_evaluation_message(file, oov_choice, time_type=time_type, time_units=time_units, remove_repeats=remove_repeats)
            if not data_lists_local:
                return evaluation_error(evaluation_message, replacement_df)
            switch_results, lexical_results = run_switch(data_lists_local, switch, param_mode=param_mode, param_values=param_values)
            info = run_info('switches', file.filename, oov_choice, remove_repeats, time_type=time_type, time_units=time_units,
                            switch=switch, param_mode=param_mode, param_values=param_values, data=data_lists_local)
            ind_stats = indiv_desc_stats(lexical_results, switch_results)
            agg_stats = agg_desc_stats(switch_results)
            forager_vocab = get_vocab_table()

            results = {"lexical_results" : lexical_results,
                        "switch_results" : switch_results,
                        "individual_descriptive_stats" : ind_stats,
                        "aggregate_descriptive_stats" : agg_stats,
                       "evaluation_results": replacement_df,
                       "processed_data": data_df,
                       "forager_vocab": forager_vocab}
        elif switch == "sims":
            evaluation_message, replacement_df, data_df, data_lists_local = get_evaluation_message(file, oov_choice, time_type=time_type, time_units=time_units, remove_repeats=remove_repeats)
            if not data_lists_local:
                return evaluation_error(evaluation_message, replacement_df)
            sim_results = run_sims(data_lists_local)
            info = run_info('lexical', file.filename, oov_choice, remove_repeats, time_type=time_type, time_units=time_units,
                            data=data_lists_local)
            ind_stats = indiv_desc_stats(sim_results)
            forager_vocab = get_vocab_table()
            results = {"lexical_results" : sim_results,
                        "individual_descriptive_stats" : ind_stats,
                       "evaluation_results": replacement_df,
                       "processed_data": data_df,
                       "forager_vocab": forager_vocab}
        
    except Exception:
        # log the traceback (App Runner application logs) and tell the user something went wrong
        application.logger.exception("run-model failed for file %r with switch %r", file.filename, switch)
        return jsonify({'error': "Sorry! forager could not process your file because of an unexpected error. "
                                 "Please check your file, or contact us if the problem persists."}), 500

    # Compress results into zip file
    filename_head = file.filename.split(".")[0]
    
    zip_stream = BytesIO()
    with ZipFile(zip_stream, 'w') as zf:
        # Write each result as a csv file
        for name, result in results.items(): 
            filename = name + ".csv"
            zf.writestr(filename, result.to_csv(index=False))
        zf.writestr('run_info.json', json.dumps(info, indent=2) + '\n')
    zip_stream.seek(0)

    return send_file(
        zip_stream,
        as_attachment = True,
        download_name= filename_head + '_forager.zip'
    )

# About Page
@application.route('/about', methods = ['GET'])
def about():
    return render_template('about.html')
        

# Docs Page
@application.route('/docs', methods = ['GET'])
def docs():
    return render_template('docs.html')

# cite Page
@application.route('/cite', methods = ['GET'])
def cite():
    return render_template('cite.html')

# About Page
@application.route('/contact', methods = ['GET'])
def contact():
    return render_template('contact.html')


# Run on local server
if __name__ == '__main__':
    # application.debug = True  # Refreshes server when code is changed

    # AWS Elasticbeanstalk proxies to port 8000 by default
    application.run(host='127.0.0.1', port=8000)
