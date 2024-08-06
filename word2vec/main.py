# This is a rough attempt to code the general structure of
# the word2vec algorithm


# Required libraries
import numpy as np
from numpy import exp
import random
import ipdb as db
from time import time

# Required custom libraries
from skipGram.algorithm import findError as findErrorSG
from skipGram.algorithm import updateWeights as updateWeightsSG
from CBOW.algorithm import findError as findErrorCBOW
from CBOW.algorithm import updateWeights as updateWeightsCBOW
from CBOW.algorithm import extractTrainingSample as extractTrainingSample


from fileHandling.fileHandling import loadCorpus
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
#################################
##### RUNNING main.py ###########
#################################
\n\n
Execution start time: 
'''
+ timeString + 
'''
\n\n
''')
resultHandle.write('''
#################################
##### RUNNING main.py ###########
#################################
\n\n
Execution start time: 
'''
+ timeString + 
'''
\n\n
''')

# Set parameters
################

vocabularySize = 1000

[corpus, vocabulary] = loadCorpus('./input/wiki_wlp.txt', vocabularySize)

vocabularySize = len(vocabulary)

corpusSize = len(corpus)

embeddingSize = 25

trainingLength = 25

stepSize = 0.001

contextSpread = 2

sampleSize = 10000

# Set distribution for initialisation of weight matrix
# Currently, this is a gaussian
Mean = 0
Variance = 5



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

	print("Use a step size of: ")
	stepSize = float(input())
	print("\n")

	print("Use an embedding size of: ")
	embeddingSize = int(input())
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
resultHandle.write('embeddingSize: ' + str(embeddingSize) + '\n')
resultHandle.write('contextSpread: ' + str(contextSpread) + '\n')
resultHandle.write('sampleSize: ' + str(sampleSize) + '\n')
resultHandle.write('corpusSize: ' + str(corpusSize) + '\n')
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
logHandle.write('embeddingSize: ' + str(embeddingSize) + '\n')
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



# Initialise variables
######################

# Initialise weight matrix 
W = np.zeros(shape=(Vs,Es))
for i in range(0,Vs,1):
	for j in range(0,Es,1):
		W[i,j] = random.gauss( Mean, Variance )




def minimiseTrainingSample( W, stepSize, inputIndex, outputIndex, resultHandle, logHandle ):

	Vs = len(vocabulary)
	Es = len(W[0][:])

	# Train
	logHandle.write("Start of main function.\n")

	# Find error for random initialisation
	error = findErrorCBOW( W, stepSize, inputIndex, outputIndex, Vs, Es, resultHandle, logHandle )
	resultHandle.write("Initial error: " + str(error) + "\n")

	for i in range(0,trainingLength,1):
		W = updateWeightsCBOW( W, stepSize, inputIndex, outputIndex, Vs, Es, resultHandle, logHandle )
		error = findErrorCBOW( W, stepSize, inputIndex, outputIndex, Vs, Es, resultHandle, logHandle )
		resultHandle.write("Step " + str(i) + " error: " + str(error) + "\n")
		print("Error after step " + str(i) + " is: " + str(error))

	print("\n\nEXECUTION COMPLETED SUCCESSFULLY\n\n")




# Loop over corpus
def minimiseTrainingSpace( sampleSize, contextSpread, vocabulary, corpus ):

	for sampleNumber in range( 0, sampleSize, 1):

		[ inputIndex, outputIndex ] = extractTrainingSample(sampleNumber, contextSpread, vocabulary, corpus)

		print("\n\n\n")
		print("Now updating for:\n")
		inputWords = []
		for j in range(0,2*contextSpread,1):
			inputWords.append(vocabulary[inputIndex[j]])
		print("Context words: " + str(inputWords) + "\n")
		print("Output word is: " + str(vocabulary[outputIndex]) + "\n\n")

		minimiseTrainingSample( W, stepSize, inputIndex, outputIndex, resultHandle, logHandle )

minimiseTrainingSpace( sampleSize, contextSpread, vocabulary, corpus )








### PLAN ###
############
a='''
Create a function taking:
- a training sample producing function
	- in the CBOW case, this is a function f(sampleNumber) that returns
	[ [inputIndices,...,...] , outputIndex ] 
	- in my implementation, it is a function of:
		- contextSpread
		- vocabulary
		- corpus
- 
'''
