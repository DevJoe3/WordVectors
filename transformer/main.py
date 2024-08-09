# This is a rough attempt to code the general structure of
# the transormer algorithm


# Required libraries
import numpy as np
from numpy import exp
import random
import ipdb as db

# Required custom algorithm libraries
from transformer.algorithm import findError as findErrortransformer
from transformer.algorithm import updateWeights as updateWeightstransformer
from transformer.algorithm import extractTrainingSample as extractTrainingSample
from transformer.algorithm import minimiseTrainingSpace as minimise

# Required custom libraries for formatting
from fileHandling.fileHandling import loadCorpus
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
#############################################
##### RUNNING TRANSFORMER main.py ###########
#############################################
\n\n
Execution start time: 
'''
+ timeString + 
'''
\n\n
''')
resultHandle.write('''
#############################################
##### RUNNING TRANSFORMER main.py ###########
#############################################
\n\n
Execution start time: 
'''
+ timeString + 
'''
\n\n
''')

# Set parameters
################

#[vocabulary, W] = loadWordVectors('./input/wordVectors.tsv')

# We will use the corpus to create input and output training pairs
# The input will be the first half of a sentence
# The output will be the later half
[corpus, vocabulary] = loadCorpus('./input/wiki_wlp.txt', 1000)

# Convert an array of corpus text to an array of sentences
# Each sentence has words separated by the delimiter
delimiter = '\t'
sentences = corpusToSentences(corpus, delimiter)

vocabularySize = len(vocabulary)

#embeddingSize = 10

trainingLength = 10

stepSize = 0.001

#contextSpread = 2

sampleSize = 10

# Set distribution for initialisation of weight matrix
# Currently, this is a gaussian
Mean = 0
Variance = 5



# Allow the user to override default parms
##########################################
print('''
#############################################
##### RUNNING TRANSFORMER main.py ###########
#############################################
\n\n
''')

print("\nSet custom parameters? (Enter 'Yes' to set custom. Enter an empty string for no): ")
choice = input()
print("\n")

if choice != "":
	print("\nSet the number of steps to perform: ")
	trainingLength = int(input())
	print("\n")

	print("Use a step size of: ")
	stepSize = float(input())
	print("\n")

#	print("Use an embedding size of: ")
#	embeddingSize = int(input())
#	print("\n\n\n")

#	print("Use a context spread of: ")
#	contextSpread = int(input())
#	print("\n\n\n")

	print("Use a sample size of: ")
	sampleSize = int(input())
	print("\n\n\n")



# Log settings
##############
resultHandle.write('''
Parameters
##########
\n
''')
resultHandle.write('stepSize: ' + str(stepSize) + '\n')
resultHandle.write('trainingLength: ' + str(trainingLength) + '\n')
resultHandle.write('vocabularySize: ' + str(vocabularySize) + '\n')
#resultHandle.write('embeddingSize: ' + str(embeddingSize) + '\n')
#resultHandle.write('contextSpread: ' + str(contextSpread) + '\n')
resultHandle.write('sampleSize: ' + str(sampleSize) + '\n')
#resultHandle.write('corpusSize: ' + str(corpusSize) + '\n')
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
logHandle.write('trainingLength: ' + str(trainingLength) + '\n')
logHandle.write('vocabularySize: ' + str(vocabularySize) + '\n')
#logHandle.write('embeddingSize: ' + str(embeddingSize) + '\n')
logHandle.write('\n\n')
logHandle.write('''
Results
##########
\n
''')


# Create abbreviations
V = vocabulary
Vs = vocabularySize
#Es = embeddingSize



# Minimise
######################

# This will actually return a set of weight matrices
W = minimise( sampleSize, trainingLength, vocabulary, sentences, stepSize, resultHandle, logHandle )

# Write results to file
wordVectorFile = "./output/wordVectors.tsv"
open(wordVectorFile, 'w').close()
wordVectorHandle = open(wordVectorFile,"a")
delimiter = '\t'

for i in range(0,len(vocabulary),1):

	line = vocabulary[i] + delimiter

	for j in range(0, Es, 1):
		line = line + str(W[i,j]) + delimiter

	wordVectorHandle.write(line + '\n')
