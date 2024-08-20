# This is a rough attempt to code the general structure of
# the word2vec algorithm


# Required libraries
import numpy as np
from numpy import exp
import random
import re
import ipdb as db




# Algorithm
###########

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

# Return a unique input-output training pair for a given sampleNumber
# Returned values are the indices of the words in the 'vocabulary'
def extractTrainingSample(sampleNumber, vocabulary, sentences):

	inputIndex = []
	outputIndex = []

	vocabularySize = len(vocabulary)

	fullSentence = sentences[sampleNumber]

	delimiter = '\t'

	input = ['']
	wordNumber = 0

	sentenceArray = re.split(r'\t+',fullSentence)

	# Split sentence in half for input and output
	sentenceSize = len(sentenceArray)
	midPoint = int(np.floor(sentenceSize/2))

	inputWords = sentenceArray[0:midPoint]
	outputWords = sentenceArray[midPoint:sentenceSize]

	# Loop over input words
	for i in range(0,len(inputWords),1):
		# Loop over vocabulary
		for j in range(0,len(vocabulary),1):
			if( inputWords[i] == vocabulary[j] ):
				inputIndex.append(j)
				break

	# Loop over output words
	for i in range(0,len(outputWords),1):
		# Loop over vocabulary
		for j in range(0,len(vocabulary),1):
			if( outputWords[i] == vocabulary[j] ):
				outputIndex.append(j)
				break

	return [inputIndex,outputIndex]


def minimiseTrainingSample( W, stepSize, trainingLength, inputIndex, outputIndex, resultHandle, logHandle ):

	Vs = len(W[:,0])
	Es = len(W[0][:])
	
	# Train
	logHandle.write("Start of main function.\n")

	# Find error for random initialisation
	error = findError( W, stepSize, inputIndex, outputIndex, Vs, Es, resultHandle, logHandle )
	resultHandle.write("Initial error: " + str(error) + "\n")

	for i in range(0,trainingLength,1):
		W = updateWeights( W, stepSize, inputIndex, outputIndex, Vs, Es, resultHandle, logHandle )
		error = findError( W, stepSize, inputIndex, outputIndex, Vs, Es, resultHandle, logHandle )
		resultHandle.write("Step " + str(i) + " error: " + str(error) + "\n")
		print("Error after step " + str(i) + " is: " + str(error))

	print("\n\nEXECUTION COMPLETED SUCCESSFULLY\n\n")
	return W



# Loop over corpus
def minimiseTrainingSpace( sampleSize, trainingLength, vocabulary, sentences, stepSize, resultHandle, logHandle ):

	# Set distribution for initialisation of weight matrix
	# Currently, this is a gaussian
	Mean = 0
	Variance = 5

	Vs = len(vocabulary)

	# Initialise weight matrix 
#	W = np.zeros(shape=(Vs,Es))
#	for i in range(0,Vs,1):
#		for j in range(0,Es,1):
#			W[i,j] = random.gauss( Mean, Variance )



	# Loop over all samples
	for sampleNumber in range( 0, sampleSize, 1):


		# Return first half of the sentence as word indices
		# Return the last half of the sentence as word indices
		[ inputIndex, outputIndex ] = extractTrainingSample(sampleNumber, vocabulary, sentences)

		print("\n\n\n")
		print("Now updating for:\n")
		inputWords = []
		outputWords = []
		for j in range(0,len(inputIndex),1):
			inputWords.append(vocabulary[inputIndex[j]])
		for j in range(0,len(outputIndex),1):
			outputWords.append(vocabulary[outputIndex[j]])
		print("Input words: " + str(inputWords) + "\n")
		print("Output words: " + str(outputWords) + "\n\n")

		# W should be an array of weights for the entire transformer
		W = minimiseTrainingSample( W, stepSize, trainingLength, inputIndex, outputIndex, resultHandle, logHandle )

	return W








# The implementation of the base weight class
# All possible architecture parameters are a subclass of this
# If the parameter in question is linear, then this class may be used
# Specifically, this class method 'findUpdateMatrix' is simply: df/dx = d(cx)/dx = c
class weight:

	# Attributes
#	input
#	output
#	updateMatrix
#	weight
#	children
#	parentNumber
#	parentsRemaining
#	parentGradient

	# Constructor
	def __init__(self, rowNum = 5, colNum = 5, mu = 0, sigma = 1):
		self.init(rowNum, colNum, mu, sigma)

	def init(self, rowNum = 5, colNum = 5, mu = 0, sigma = 1):
		# init
		self.weight = np.zeros(shape=(rowNum,colNum))
		self.updateMatrix = np.zeros(shape=(rowNum,colNum))

		for i in range(0,rowNum,1):
			for j in range(0,colNum,1):
				self.weight[i,j] = random.gauss(mu,sigma)

	# Methods
	def findUpdateMatrix(self, futureError):
		# Given the error gradient of all future steps: dE/dF
		# Find the gradient of this weight: dE/dW
		# This will be [dE/dF]*[dF/dW]
		#
		# Set self.updateMatrix accordingly

		# calculate here .....

		self.updateMatrix = futureError

	def updateWeight(self, learnRate):
		# Use self.updateMatrix to update self.weight

		self.weight = self.weight + learnRate*self.updateMatrix

	def setInput(self, input):
		# Set the current input during a forward pass

		self.input = input

	def setOutput(self, output):
		# Set the current input during a forward pass

		self.output = output

	def initialiseWeight(self, mean, variance):
		# Initialise self.weight using mean and variance

		self.weight = random.normal(mean,variance)

	def attemptUpdate(self):
		# run update function if parentsRemaining == 1
		print(1)

	def addChild(self, weight):
		# Add a weight to the dependency list
		print(1)

	def addParent(self):
		# Increment the parent count
		self.parentCount = self.parentCount + 1




class transformer:

	# Set all weights
#	encoder = encoder(headNumber = 4, feedForwardDimension = )
#	decoder = decoder()


	def __init__(self):

		self.decoder= decoder()

	# Build the transformer
#	def build(self):

		# Start from the output, and move backwards
#		self.decoder.output



#class encoder:
#	attention = attention.init(headNumber)
#	feedForward = feedForward.init(dimension)

class decoder:

#	attentionMasked

	def __init__(self):

		self.output = weightToError()
		self.feedForward = feedForward()
		self.attention = attention(4)

class attention:

	def __init__(self, headNumber):
		self.norm = norm()

		self.heads = []
		for i in range( 0, headNumber, 1):
			self.heads.append(head())

		self.output = weight()

class head:

	def __init__(self):
		self.query = query()
		self.key = key()
		self.value = value()


class feedForward:

	def __init__(self):
		self.norm = norm()
		self.output = affine()
		self.input = affineReLu()


class affineReLu(weight):

	def __init__(self, biasRowNum = 5, biasColNum = 5, weightRowNum= 5, weightColNum = 5):
		self.biasReLu = biasReLu(biasRowNum, biasColNum)
		self.weight = weight(weightRowNum, weightColNum)

	def findUpdateMatrix():
		updateMatrix = stuff


class affine:

	def __init__(self, biasRowNum = 5, biasColNum = 5, weightRowNum = 5, weightColNum = 5):
		self.bias = bias(biasRowNum,biasColNum)
		self.weight = weight(weightRowNum,weightColNum)

	def findUpdateMatrix():
		updateMatrix = stuff


class norm:

	def __init__(self, rowNum = 5, colNum = 5):
		self.bias = bias(rowNum, colNum)
		self.gain = gain(rowNum, colNum)


class weightToError(weight):

	def __init__(self, rowNum = 5, colNum = 1):
		self.init(rowNum, colNum)

	def findUpdateMatrix(self, V, t):
		# -I_jk * V_jt + [e^R_l * d_l]^-1 * e^R_n * I_jk * V_jn
		# Where R_i = I_ij * W_j
		#	C_j = e^R_n * V_jn
		#
		# Write contractions implicitly
		# -A[k] + [B]^-1 * C[j] * I[j,k]
		# -A[k] + [B]^-1 * D[k]

		# Store useful quantities
		VrowNum = V.shape[0]
		VcolNum = V.shape[1]

		W = self.weight
		I = self.input

		IrowNum = I.shape[0]
		IcolNum = I.shape[1]
		WrowNum = W.shape[0]
		WcolNum = W.shape[1]

		# Now calculate implicit quantities
		A = np.zeros(shape=(IcolNum,1))
		for k in range(0, IcolNum, 1):
			for j in range(0, VrowNum, 1):
				A[k] = I[j,k] * V[j,t]

		R = np.zeros(shape=(IrowNum,1))
		for i in range(0,IrowNum,1):
			for j in range(0,IcolNum,1):
				R[i,0] = R[i,0] + I[i,j] * W[0,j]

		B = 0
		for l in range(0,IrowNum,1):
			B = B + np.exp( R[l,0] )

		C = np.zeros(shape=(VrowNum,1))
		for j in range(0,VrowNum,1):
			for n in range(0,IrowNum,1):
				C[j,0] = C[j,0] + np.exp( R[n,0] ) * V[j,n]

		D = np.zeros(shape=(IcolNum,1))
		for k in range(0,IcolNum,1):
			for j in range(0,IrowNum,1):
				D[k] = D[k,0] + C[j,0] * I[j,k]

		for k in range(0,WrowNum,1):
			self.updateMatrix[k] = -A[k,0] + B**-1 * D[k,0]




class bias(weight):

	def __init__(self, rowNum = 5, colNum = 5):
		self.init(rowNum,colNum)

	def findUpdateMatrix():
		print(1)

	def updateChildren():
		# Derive the unique gradient relating
		# this weight to its child weight(s)
		# That is, find dE/d(child)
		# Then, attempt to update the child with 'child.attemptUpdate'
		#
		# NOTE: If this fails, I must store this gradient, 'dE/d(Child)',
		# In the child weight, for later use
		print(1)

class gain(weight):

	def __init__(self, rowNum = 5, colNum = 5):
		self.init(rowNum,colNum)


class biasReLu(weight):

	def __init__(self, rowNum = 5, colNum = 5):
		self.init(rowNum,colNum)


class query(weight):
	def __init__(self, rowNum = 5, colNum = 5):
		self.init(rowNum, colNum)


class key(weight):
	def __init__(self, rowNum = 5, colNum = 5):
		self.init(rowNum, colNum)


class value(weight):
	def __init__(self, rowNum = 5, colNum = 5):
		self.init(rowNum, colNum)
