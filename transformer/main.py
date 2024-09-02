# This is the main script for executing the transformer training process

# Required libraries
import numpy as np
from numpy import exp
import random
import ipdb as db
from time import time

# Required custom algorithm libraries
import transformer.algorithm as algorithm
from transformer.algorithm import minimiseTrainingSpace as minimiseTrainingSpace
from transformer.algorithm import extractTrainingSample as extractTrainingSample

# Required custom libraries for formatting
from fileHandling.fileHandling import loadCorpus
from fileHandling.fileHandling import loadVocabularyMatrix
from fileHandling.fileHandling import corpusToSentences
from general.time import showTime



# Set log info
##############

logFile = "./output/log.txt"
resultFile = "./output/results.txt"
open(logFile, 'w').close()
open(resultFile, 'w').close()
logHandle = open(logFile,"a")
resultHandle = open(resultFile,"a")

# Find current locale time
timeString = showTime()
print(timeString)


logHandle.write('''
#####################################
##### RUNNING TRANSFORMER ###########
#####################################
\n\n
Execution start time: 
'''
+ timeString + 
'''
\n\n
''')
resultHandle.write('''
#####################################
##### RUNNING TRANSFORMER ###########
#####################################
\n\n
Execution start time: 
'''
+ timeString + 
'''
\n\n
''')

# Set parameters
################

# NOTE:
#	The vocabulary and corpus MUST match up with that of the W2V output being used
#	That is, the transformer corpus and vocabulary must be a subset of the W2V vocabulary

# We will use the corpus to create input and output training pairs
# The input will be the first n words of a sentence, followed by padding
# The output will be the next word (word n+1)


# W2V Independant Paramters
###########################
# NOTE:
#	The following parameters may be altered regardless of the training conditions
#	present during the W2V process	

# How many samples to minimise over
trainingLength = 1

# Number of steps for each training sample
steps = 10

# Step size for each backpropagation step
stepSize = 0.0001

# Maximum sentence length handled by the transformer
maximumSentenceLength = 40

# TESTING PARAMETER
sampleSize = 100

# The character that separates words in the corpus
delimiter = '\t'


# Architecture Parameters
#########################

# Feed Forward Dimension
FFDimension = 20



# W2V Dependant Paramters
###########################
# NOTE:
#	The following parameters MUST be equal to those used during the W2V training
#	process. If you wish to alter them, you MUST retrain W2V with the desired
#	parameter values also.

corpusSize = 1000

embeddingSize = 5


# Random Parameters
###################
seedNumber = random.randint(1,12345678901234567890)
random.seed(seedNumber)




# Allow the user to override default parms
##########################################
print('''
#################################
##### RUNNING main.py ###########
#################################
\n\n
''')

print("\nSet custom parameters? (Enter 'Yes' to set custom. Enter an empty string for no): ")
choice = input()
print("\n")

if choice != "":
	print("\nSet the number of steps to perform: ")
	trainingLength = int(input())
	print("\n")

	print("\nSet the number of steps to perform: ")
	steps = int(input())
	print("\n")

	print("Use a step size of: ")
	stepSize = float(input())
	print("\n")

	print("Use a maximumSentenceLength of: ")
	maximumSentenceLength = int(input())
	print("\n")

	print("Use a sampleNumber of: ")
	sampleNumber = int(input())
	print("\n")

	print("Use a FFDimension of: ")
	FFDimension = int(input())
	print("\n")

	print("Use an Embedding size of: ")
	embeddingSize = int(input())
	print("\n")





# Load Required Variables
#########################

# Load the corpus and vocabulary used for W2V
[corpus, vocabulary] = loadCorpus('./input/wiki_wlp.txt', corpusSize)

# Add 3 for the special transformer tokens, <START>, <END> and <PAD>
vocabularySize = len(vocabulary) + 3

# Convert the W2V vocabulary to the transformer vocab matrix
# NOTE:
#	There will be 3 additional tokens in the transformer vocabulary that
#	are not in the W2V vocabulary. These are <START>, <END> and <PAD>
[vocabularyMatrix, vocabulary] = loadVocabularyMatrix('./input/vocabMatrix.tsv',vocabularySize,embeddingSize)

# Convert an array of corpus text to an array of sentences
# Each sentence has words separated by the delimiter
sentences = corpusToSentences(corpus, delimiter)



# Log settings
##############
resultHandle.write('''
Parameters
##########
\n
''')
resultHandle.write('stepSize: ' + str(stepSize) + '\n')
resultHandle.write('steps: ' + str(steps) + '\n')
resultHandle.write('trainingLength: ' + str(trainingLength) + '\n')
resultHandle.write('vocabularySize: ' + str(vocabularySize) + '\n')
resultHandle.write('embeddingSize: ' + str(embeddingSize) + '\n')
resultHandle.write('sampleSize: ' + str(sampleSize) + '\n')
resultHandle.write('corpusSize: ' + str(corpusSize) + '\n')
resultHandle.write('FeedForward Dimension: ' + str(FFDimension) + '\n')
resultHandle.write('maximumSentenceLength: ' + str(maximumSentenceLength) + '\n')
resultHandle.write('randomSeedNumber: ' + str(seedNumber) + '\n')
resultHandle.write('\n\n')
resultHandle.write('''
Results
##########
\n
''')

logHandle.write('''
Parameters
##########
\n
''')
logHandle.write('stepSize: ' + str(stepSize) + '\n')
logHandle.write('steps: ' + str(steps) + '\n')
logHandle.write('trainingLength: ' + str(trainingLength) + '\n')
logHandle.write('vocabularySize: ' + str(vocabularySize) + '\n')
logHandle.write('embeddingSize: ' + str(embeddingSize) + '\n')
logHandle.write('sampleSize: ' + str(sampleSize) + '\n')
logHandle.write('corpusSize: ' + str(corpusSize) + '\n')
logHandle.write('FeedForward Dimension: ' + str(FFDimension) + '\n')
logHandle.write('maximumSentenceLength: ' + str(maximumSentenceLength) + '\n')
logHandle.write('randomSeedNumber: ' + str(seedNumber) + '\n')
logHandle.write('\n\n')
logHandle.write('''
Results
##########
\n
''')



# Create abbreviations
V = vocabulary
Vs = vocabularySize
Es = embeddingSize
VM = vocabularyMatrix
d = embeddingSize
L = maximumSentenceLength
FFd = FFDimension

# Instantiate the transformer
trans = algorithm.transformer()


# For testing, I assume:
#	word embedding dimension = 10
#	vocab size = 100
# 	sentence length =5
#inputLength = 5



# Initialise Weights
trans.decoder.output.init(L,1)

trans.decoder.feedForward.norm.bias.init(d,L)
trans.decoder.feedForward.norm.gain.init(d,L)

trans.decoder.feedForward.output.bias.init(d,L)
trans.decoder.feedForward.output.weightReLu.init(d,FFd)

trans.decoder.feedForward.input.bias.init(FFd,L)
trans.decoder.feedForward.input.weight.init(FFd,d)


# Perform Forward Pass

#[inputIndex,outputIndex] = extractTrainingSample(sampleNumber,vocabulary,sentences,L)

#outputIndex = outputIndex[0]
#T = minimiseTrainingSample(trans,VM,inputIndex,outputIndex,steps,stepSize,resultHandle,logHandle,vocabulary)
T = minimiseTrainingSpace(trans,VM,steps,stepSize,sampleSize,sentences,maximumSentenceLength,vocabulary,resultHandle,logHandle)



#	[trans,error] = forwardPass(trans, inputMatrix, V, t)
error = T.decoder.output.error
print("Error is: " + str(error))





# Minimise
######################

#W = minimise( sampleSize, contextSpread, trainingLength, vocabulary, corpus, Es, stepSize, resultHandle, logHandle )

# Write results to file
# ... what is the transformer equivalent ?



def main():

	#db.set_trace()
	a = 1



def initMat(row,col):

	M = np.zeros(shape=(row,col))
	for i in range(0,row,1):
		for j in range(0,col,1):
			M[i,j] = random.gauss(1,1)
	return M


# This function executes a forward pass of a transformer
# Args are:
#	T = a transformer object
#	I = an input matrix of shape [nxd]
#	V = the vocabulary - of shape [vxd]
#	t = the target output index in the vocabulary
#	where:
#		n = number of words in a sentence
#		d = dimension of the word embedding
#		v = the number of words in the vocabulary

def backPropagate(T,steps,stepSize):

	# Output
	T.decoder.output.findUpdateMatrix(V,1)
	T.decoder.output.findInputGradient(V,1)

	# FF Norm Bias
	O = T.decoder.output.inputGradient
	T.decoder.feedForward.norm.bias.setInput(I)
	T.decoder.feedForward.norm.bias.findUpdateMatrix(O)
	T.decoder.feedForward.norm.bias.findInputGradient(O)

	# FF Norm Gain
	O = T.decoder.feedForward.norm.bias.inputGradient
	T.decoder.feedForward.norm.gain.setInput(I,I)
	T.decoder.feedForward.norm.gain.findMean()
	T.decoder.feedForward.norm.gain.findVariance()
	T.decoder.feedForward.norm.gain.findUpdateMatrix(O)
	T.decoder.feedForward.norm.gain.findInputGradient(O)




def forwardPass(T,I,V,t):

	T.decoder.feedForward.norm.gain.setInput(I,I)
	T.decoder.feedForward.norm.gain.findMean()
	T.decoder.feedForward.norm.gain.findVariance()
	T.decoder.feedForward.norm.gain.findOutput()

	I = T.decoder.feedForward.norm.gain.output
	T.decoder.feedForward.norm.bias.setInput(I)
	T.decoder.feedForward.norm.bias.findOutput()

	I = T.decoder.feedForward.norm.bias.output
	T.decoder.output.setInput(I)
	T.decoder.output.findOutput(V,t)
	T.decoder.output.findError()

	E = T.decoder.output.error

	return [T,E]

main()
