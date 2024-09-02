---------------------
#####################
#### Transformer ####
#####################
---------------------

A shared repository for the development of a Transformer model from first principles.
While extensible, the current implementation is a decoder-only architecture, suitable for text
generation.

#################
## Quick Start ##
#################

To run the transformer, execute the shell script:
"./run.sh"

This script:
1) Executes the W2V training process
2) Stores the results in "./wordVectors/output/wordVectors.tsv"
3) copies the results to "./transformer/input/vocabMatrix.tsv"
4) Executes the transformer training process

##############
## Overview ##
##############

# W2V
#####
The word to vec programme loads and input corpus from "/input/".
Using this corpus, it minimises using the word to vec algorithm.

# Transformer
#############
The transformer programme loads:
1) an input vocab matrix from "/input/vocabMatrix.tsv"
2) an input corpus from "/input/"
Using this corpus, it minimises the prediction error of the subsequent word.

# Example
Using a sample sentence of:
["Once","upon","a","time","there","was","a","small","town","."]

A possible input to the transformer could be:
["Once","upon","a","time","there","<PAD>","<PAD>","<PAD>","<PAD>","<PAD>","<PAD>","<PAD>"]

The target output would then be:
"was"

# Input Length
Note that, if the sample sentence length is less than the transformer input length:
- the input is padded with "<PAD>" tokens
and, if the sample sentence length is greater than the transformer input length:
- the input is truncated to be of the required length

# Training Method
Both algorithms, W2V and the transformer, follow the same training structure:
1) The input corpus is parsed into the required state:
	a) for W2V, this is an array with each element a word in the input corpus
	b) for the transformer, this input is an array with each element a sentence in the corpus.
		Each word in each sentence is separated by some delimiter not contained in the vocabulary.
		In my current implementation, I use a tab character, '\t'. 
2) For the training space, the algorithm:
	a) selects the first sample from the training space
	b) back propagates over this sample for N steps
	c) moves to the next sample in the training space
	d) repeats steps (b) and (c) until the training space is exhausted

# GitHub Notes
##############

# Authentication via CLI
In 2021, github altered CLI security requirements. Historically, a user could access repositories
via a CLI by account password authentication. This is no longer possible.

Now, a 'Personal Access Token' must be used. To generate a PAT:
1) In a browser, open a github.com page and sign in.
2) In the upper right-hand corner, click your profile icon.
3) Select settings.
4) Select Developer Settings.
5) Select Personal Access Tokens
6) On this page, create and access token.

To use the access token, execute git commands to github as usual. When asked for a password, enter
the PAT and not your regular account password.

# How to store an access token locally
Due to PATs being long, it may be convenient to store the password within git locally.

To do this, within the local git repository:
1) execute `git config --global credential.helper store`

The next time you interact with the remote Github repository, you will be asked to enter a
username and password. After entering the username and PAT, it will then be stored in the
local git repository. You will not need to enter either your username or PAT again from this
local repository.
