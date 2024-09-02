# This is a rough attempt to code the general structure of
# the word2vec algorithm


# Required libraries
import numpy as np
from numpy import exp
import random
import ipdb as db




# Algorithm
###########


# Pass in a weight matrix, w, of dimension [V]x[D]
#
# Pass in a scalar step size, dw, this is the learning rate
#
# Pass in a vector of input indices, 'inputIndex', of dimension equal to the context size
#
# Pass in a scalar output index, 'outputIndex'
#
# Pass in the vocabulary size, Vs
#
# Pass in the embedding size, Es
#
# Pass in a handle to a result file, 'resultHandle'
#
# Pass in a handle to a log file, 'logHandle'
#
def findError( W, stepSize, inputIndex, outputIndex, Vs, Es, resultHandle, logHandle ):

	logHandle.write("\nStart of updateWeights function.\n\n")


	# Set context size
	c = len(inputIndex)

	# Create input vector
	I = np.zeros(Vs)
	for i in range(0,c,1):
		I[inputIndex[i]] = 1/c

	# Create average word vector
	A = np.zeros(Es)
	for i in range(0,c,1):
		for j in range(0,Es,1):
			A[j] = A[j] + W[inputIndex[i],[j]]/c

	# Calculate all overlaps
	O = np.zeros(Vs)
	for i in range(0,Vs,1):
		for j in range(0,Es,1):
			O[i] = O[i] + W[i,j]*A[j]

	# Calculate overlap exponential
	expO = np.zeros(Vs)
	for i in range(0,Vs,1):
		expO[i] = exp(O[i])

	# Calculate the normalisation constant
	const = 0
	for i in range(0,Vs,1):
		const = const + expO[i]

	# Calculate the error for the output word
	error = 1 - expO[outputIndex]/const

	return error


# Pass in a weight matrix, w, of dimension [V]x[D]
#
# Pass in a scalar step size, dw, this is the learning rate
#
# Pass in a vector of input indices, 'inputIndex', of dimension equal to the context size
#
# Pass in a scalar output index, 'outputIndex'
#
# Pass in the vocabulary size, Vs
#
# Pass in the embedding size, Es
#
# Pass in a handle to a result file, 'resultHandle'
#
# Pass in a handle to a log file, 'logHandle'
#
def updateWeights( W, stepSize, inputIndex, outputIndex, Vs, Es, resultHandle, logHandle ):

	logHandle.write("\nStart of updateWeights function.\n\n")


	# Set context size
	c = len(inputIndex)

	# Create input vector
	I = np.zeros(Vs)
	for i in range(0,c,1):
		I[inputIndex[i]] = 1/c

	# Create average word vector
	A = np.zeros(Es)
	for i in range(0,c,1):
		for j in range(0,Es,1):
			A[j] = A[j] + W[inputIndex[i],[j]]/c


	# Calculate all overlaps
	O = np.zeros(Vs)
	for i in range(0,Vs,1):
		for j in range(0,Es,1):
			O[i] = O[i] + W[i,j]*A[j]

	# Calculate overlap exponential
	expO = np.zeros(Vs)
	for i in range(0,Vs,1):
		expO[i] = exp(O[i])

	# Calculate the normalisation constant
	const = 0
	for i in range(0,Vs,1):
		const = const + expO[i]

	# Calculate the error for all words
	error = np.zeros(Vs)
	for i in range(0,Vs,1):
		error[i] = - expO[i]/const
	error[outputIndex] = 1 + error[outputIndex]


	# log values
	logHandle.write("Update variables are:\n")
	logHandle.write("Average 1-hot vector: " + str(I) + "\n")
	logHandle.write("Average input vector: " + str(A) + "\n")
	logHandle.write("Overlaps: " + str(O) + "\n")
	logHandle.write("Norm constant: " + str(const) + "\n\n")
	logHandle.write("Errors: " + str(error) + "\n\n")

	logHandle.write("Probability of output word: " + str(expO[outputIndex]/const) + "\n\n")


	
	# Now calculate the update matrix
	# This is comprised of two terms:
	#	alpha + beta
	# alpha scales each input vector by its error
	# beta adds the average vector to each word scaled by it error
	dW = np.zeros([Vs,Es])
	for i in range(0,Vs,1):
		for j in range(0,Es,1):
			alpha = I[i]*error[i]*W[i,j]
			beta = error[i]*A[j]
			dW[i,j] = alpha + beta
	logHandle.write("Update matrix is:\n")
	logHandle.write(str(dW) + "\n\n")


	# Update weight matrix
	for i in range(0, Vs, 1):
		for j in range(0, Es, 1):
			W[i,j] = W[i,j] + stepSize * dW[i,j]
	logHandle.write("New weight matrix is:\n")
	logHandle.write(str(W) + "\n\n")

	return W

# Return an array of inputIndex and a scalar outputIndex
# There should be a 1-1 mapping from sampleNumber to sample set returned
def extractTrainingSample(sampleNumber, contextSpread, vocabulary, corpus):

	inputIndex = []

	vocabularySize = len(vocabulary)

	# Ensure we start at the right place
	corpusOutputIndex = sampleNumber + contextSpread

	# Find the input indices before and after our word
	for relativeIndex in range( -contextSpread, contextSpread + 1, 1 ):

		# Ignore the output word
		if( relativeIndex != 0 ):

			# Find this input word
			word = corpus[corpusOutputIndex + relativeIndex]

			# Find the vocab index of this word
			for i in range(0, vocabularySize, 1):
				if( word == vocabulary[i] ):
					inputIndex.append( i )
					break

				if( i == vocabularySize ):
					print( "ERROR! Context word not found in vocabulary..." )

	# Find the index for the output word
	for j in range(0, vocabularySize, 1):
		if( corpus[corpusOutputIndex] == vocabulary[j] ):
			outputIndex = j

	return [ inputIndex, outputIndex ]


def minimiseTrainingSample( W, stepSize, trainingLength, inputIndex, outputIndex, resultHandle, logHandle, sampleNumber, sampleSize ):

	Vs = len(W[:,0])
	Es = len(W[0][:])

	# Train
	logHandle.write("Start of main function.\n")

	# Find error for random initialisation
	error = findError( W, stepSize, inputIndex, outputIndex, Vs, Es, resultHandle, logHandle )
#	resultHandle.write("Initial error: " + str(error) + "\n")

	for i in range(0,trainingLength,1):
		W = updateWeights( W, stepSize, inputIndex, outputIndex, Vs, Es, resultHandle, logHandle )
		error = findError( W, stepSize, inputIndex, outputIndex, Vs, Es, resultHandle, logHandle )
#		resultHandle.write("Step " + str(i) + " error: " + str(error) + "\n")
#		print("Error after step " + str(i) + " of " + str(trainingLength) + " is: " + str(error))
		print("Sample " + str(sampleNumber) + " of " + str(sampleSize) + ", step " + str(i) + " of " + str(trainingLength) + ". Error is: " + str(error))
		logHandle.write("Error after step " + str(i) + " of " + str(trainingLength) + " is: " + str(error))


	resultHandle.write("Step " + str(i) + " of " + str(trainingLength) + " error: " + str(error) + "\n")
	print("\n\nEXECUTION COMPLETED SUCCESSFULLY\n\n")
	return W



# Loop over corpus
def minimiseTrainingSpace( sampleSize, contextSpread, trainingLength, vocabulary, corpus, embeddingSize, stepSize, resultHandle, logHandle ):

	# Set distribution for initialisation of weight matrix
	# Currently, this is a gaussian
	Mean = 0
	Variance = 5

	Vs = len(vocabulary)
	Es = embeddingSize

	# Initialise weight matrix 
	W = np.zeros(shape=(Vs,Es))
	for i in range(0,Vs,1):
		for j in range(0,Es,1):
			W[i,j] = random.gauss( Mean, Variance )

	for sampleNumber in range( 0, sampleSize, 1):

		[ inputIndex, outputIndex ] = extractTrainingSample(sampleNumber, contextSpread, vocabulary, corpus)


		# Log progress
		logHandle.write("\nSample Number: " + str(sampleNumber) + " of " + str(sampleSize) + "\n")
		logHandle.write("Target Word: " + str(vocabulary[outputIndex]) + "\n")
		resultHandle.write("\nSample Number: " + str(sampleNumber) + " of " + str(sampleSize) + "\n")
		resultHandle.write("Target Word: " + str(vocabulary[outputIndex]) + "\n")


		print("\n\n\n")
		print("Now updating for:\n")
		inputWords = []
		for j in range(0,2*contextSpread,1):
			inputWords.append(vocabulary[inputIndex[j]])
		print("Context words: " + str(inputWords) + "\n")
		print("Output word is: " + str(vocabulary[outputIndex]) + "\n\n")

		W = minimiseTrainingSample( W, stepSize, trainingLength, inputIndex, outputIndex, resultHandle, logHandle, sampleNumber, sampleSize )

	return W
