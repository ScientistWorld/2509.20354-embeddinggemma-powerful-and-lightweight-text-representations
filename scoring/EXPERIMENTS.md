# Experiment Overview

All experiments score one submitted embedding model, run by the evaluator itself on held-out texts.
Each reports quality with the full output vectors and with only their first 128 dimensions, so a
method cannot gain on one by giving up the other unnoticed. A method that breaks the size budget
(500M parameters, 1 GB of model files, at most 768 dimensions) fails every experiment.

## stsbenchmark_semantic_similarity

Tests whether the embeddings rank English sentence pairs (news, captions, forums) in the same order
as human similarity judgements.

## sickr_semantic_relatedness

Tests graded relatedness on short, compositional caption-like English sentences, where word overlap
is high and meaning differences are subtle.

## sts12_semantic_similarity

Tests similarity judgements on the STS 2012 shared-task pairs (paraphrase, video description and
machine-translation evaluation sources).

## sts13_semantic_similarity

Tests similarity judgements on the STS 2013 pairs (headlines and gloss definitions), a different mix
of genres from the other years.

## sts14_semantic_similarity

Tests similarity judgements on the STS 2014 pairs (news, forums, image captions, tweets, definitions).

## sts15_semantic_similarity

Tests similarity judgements on the STS 2015 pairs (answers, belief statements, headlines, captions).

## sts17_multilingual_similarity

Tests whether similarity is captured beyond English: monolingual Arabic, Spanish, Korean and English
pairs, and cross-lingual pairs between English and Arabic, German, Turkish, Spanish, French, Italian
and Dutch. The score averages the language pairs, so weak cross-lingual alignment shows up directly.

## banking77_classification

Tests whether the same embeddings support a different task type: fine-grained intent classification
(77 banking intents) with a linear classifier that the evaluator trains on a fixed set of labelled
texts. It guards against methods that specialise the embedding space to similarity scoring at the
expense of general-purpose use.
