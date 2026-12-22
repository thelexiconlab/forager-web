# Data

Below are descriptions of files which exist in our forager package. Primarily, the fluency list and lexical data are used in the pipeline

### Fluency Lists
The fluency list folder contains existing fluency list data that can be utilized with our pipeline. We provide two initial datasets, including the *"psych review"* dataset, which is the original dataset used in analysis in Hills TT, Jones MN, Todd PM (2012). The second dataset, is a clinical dataset from a Dartmouth Study. 

Fluency Lists should be formatted as follows:
- There are no headers in the data files
- There are two columns. The first column is the Subject ID. The second column is a fluency list item
- Each row represents a singular fluency list item from a fluency list
- Columns are delimited by a tabspace ('\t')

You are welcome to place your own fluency data in this folder, as long as they follow the specified format.

### Lexical Data
The website uses the animals data of the forager package (version 3.0), in `lexical_data/animals/`. The files are copies of the package's `data/lexical_data/animals/` folder, listed in its manifest `lexicon.json`, which forager reads with `forager/lexicon.py`:
- lexicon.json: the file for each role, the vocabulary versions and the embedding models.
- frequencies.csv: the vocabulary, in order, with the Zipf frequency of each word from the `wordfreq` package (two columns, no header; words that wordfreq does not know have 0.0001).
- phonological_matrix_2026-12-21.npz: the N by N phonological similarity between the vocabulary words (normalised edit distance between their pronunciations, 3 decimals), stored as its upper triangle (similarity x 1000), compressed. The pronunciations are from the CMU Pronouncing Dictionary and, for words it does not have, from g2p_en, a model trained on it. `lexicon.json` also names the pronunciations and the matrix of the earlier vocabulary versions, which are only in the package.
- gte-large_embeddings.npy: the GTE embedding (`thenlper/gte-large`, 1024 dimensions) of each vocabulary word. The website's semantic similarities are their cosine, computed when the data load.
- USE_embeddings.npy: the Universal Sentence Encoder embeddings used before forager 3.0. The website does not use them; they are kept so that the folder matches the package.
- vocab_removed_2026-12-20.csv: the words that vocabulary versions 2026-12-20 and 2026-12-21 remove (errors and duplicate spellings), with the word that replaces each misspelling when data are cleaned.
- vocab_added_2026-12-21.csv: the 31 words that version 2026-12-21 adds, animal names that the website's earlier vocabulary had (e.g. quokka). Their rows are the last rows of the other files. Version 2026-12-21 also maps four more misspellings to vocabulary words (e.g. daschund becomes dachshund). The website uses this version: 4,140 words.
- category_terms.txt.gz: known names of animals (see below).

`lexical_data/english_wordnet.txt.gz` holds the words of Open English WordNet, one synonym group per line. With `category_terms.txt.gz`, it lets the cleaning step leave real words alone: an entry that is a known word (e.g. dinghy) is not "corrected" into another vocabulary word (dingo).

The website uses the base vocabulary only. The forager package can also add new words to a local copy of the vocabulary; that needs language models that the website does not run.

These files are stored in Git directly, not with Git LFS, so that the website build gets the files themselves.

### Category word lists
english_wordnet.txt.gz and animals/category_terms.txt.gz were made from the following sources (words lowercased and normalised as forager normalises fluency items):

- Open English WordNet 2026 (plain edition, without proper names), https://en-word.net/. Copyright (c) 2019-present, The Open English WordNet Team. Licensed under the Creative Commons Attribution 4.0 International License (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/. Only the words of each synset are kept, as described above. Open English WordNet is derived from Princeton WordNet; its license notice:

  ```
  This software and database is being provided to you, the LICENSEE, by
  the Open English Wordnet team under the Creative Commons Attribution 4.0
  International License (CC-BY 4.0).

  Open English Wordnet 2026 Copyright 2026 by the Open English Wordnet team.

  Permission to use, copy, modify and distribute this software and
  database and its documentation for any purpose and without fee or
  royalty is hereby granted, provided that you agree to comply with
  the following copyright notice and statements, including the disclaimer,
  and that the same appear on ALL copies of the software, database and
  documentation, including modifications that you make for internal
  use or for distribution.

  WordNet 3.1 Copyright 2011 by Princeton University.  All rights reserved.

  THIS SOFTWARE AND DATABASE IS PROVIDED "AS IS" AND PRINCETON
  UNIVERSITY MAKES NO REPRESENTATIONS OR WARRANTIES, EXPRESS OR
  IMPLIED.  BY WAY OF EXAMPLE, BUT NOT LIMITATION, PRINCETON
  UNIVERSITY MAKES NO REPRESENTATIONS OR WARRANTIES OF MERCHANT-
  ABILITY OR FITNESS FOR ANY PARTICULAR PURPOSE OR THAT THE USE
  OF THE LICENSED SOFTWARE, DATABASE OR DOCUMENTATION WILL NOT
  INFRINGE ANY THIRD PARTY PATENTS, COPYRIGHTS, TRADEMARKS OR
  OTHER RIGHTS.

  The name of Princeton University or Princeton may not be used in
  advertising or publicity pertaining to distribution of the software
  and/or database.  Title to copyright in this software, database and
  any associated documentation shall at all times remain with
  Princeton University and LICENSEE agrees to preserve same.
  ```
- iNaturalist taxonomy, English common names of the animal kingdom, from "iNaturalist Taxonomy with vernaculars" (March 2025), https://doi.org/10.5281/zenodo.14975540. CC0 1.0 (public domain dedication).

### Misc 
The misc folder includes miscellaneous data needed for any testing, methods, etc. For the most part, this folder is not used. 

### Norms
The norms folder includes any categorization-based norms data, such as the Troyer Norms (which we include by default). This is where you can place any categorization data that you would like to perform analysis with.
