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
#
# Specifically, for sampleNumber 0, the output will be:
#	["<START>","<PAD>","<PAD>",.....]
# for sampleNumber 1, the output will be:
#	["Word1","<PAD>","<PAD>",.......]
# for sampleNumber 2:
#	["Word1","Word2","<PAD>",.......]
# And so on. For sampleNumber equal to the inputLength, the output will be:
#	["Word1","Word2","Word2",.....,"FinalWord",".","<END>","<PAD>","<PAD>"]

def extractTrainingSample(sampleNumber, vocabulary, sentences, inputLength):

	# Convert sample number to the i'th index of the j'th sentence
	sentenceNumber = int(np.floor(sampleNumber/(inputLength)))
	sentencePosition = sampleNumber%(inputLength)

	inputIndex = []
	outputIndex = []

	vocabularySize = len(vocabulary)

	fullSentence = sentences[sentenceNumber]

	delimiter = '\t'

	input = ['']
	wordNumber = 0

	sentenceArray = re.split(r'\t+',fullSentence)

	# Split sentence in half for input and output
#	sentenceSize = len(sentenceArray)
#	midPoint = int(np.floor(sentenceSize/2))

#	inputWords = sentenceArray[0:midPoint]
#	outputWords = sentenceArray[midPoint:sentenceSize]

	# Limit the max size of a sentence
	# Begin by padding the array
	sentenceLength = len(sentenceArray)
	for i in range(sentenceLength,inputLength,1):
		sentenceArray.append('<PAD>')
	# Next, truncate down to the limit
	sentenceArray = sentenceArray[0:inputLength]

	# Begin by padding the inputWords
	inputWords = ['<START>']
	for i in range(1,inputLength,1):
		inputWords.append('<PAD>')

	# Replace words up to our current position
	for i in range(0,sentencePosition,1):
		inputWords[i] = sentenceArray[i]

	# Set the output word
	outputWords = [sentenceArray[ sentencePosition ]]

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


# Inputs:
#	T = a transformer object
#	V = the vocabulary matrix
#	inputIndex = an array of input indices - one index for each word in the input sentence
#	outputIndex = the target output index
#		NOTE: indices are a words position in the vocabulary V
#	stepSize = the learning rate
#	steps = how many steps to perform with the provided input and output pair
#	result/logHandle = handles to result and log files
#	Vwords = an array of all vocabulary words
def minimiseTrainingSample( T, V, inputIndex, outputIndex, steps, stepSize, resultHandle, logHandle, Vwords ):

	# Log test info
	logHandle.write("Start of training sample minimisation.\n")
	
	# Find input and output words - for logging purposes
	loggingInputWords = []
	
	for i in range(0,len(inputIndex),1):
		loggingInputWords.append(Vwords[inputIndex[i]])
	loggingOutputWord = Vwords[outputIndex]
	
	logHandle.write("Input Sentence: " + str(loggingInputWords) + "\n")
	logHandle.write("Target Output: " + str(loggingOutputWord) + "\n\n")
	print("Input Sentence: " + str(loggingInputWords) + "\n")
	print("Target Output: " + str(loggingOutputWord) + "\n\n")
	

	# Find error for random initialisation
#	error = findError( W, stepSize, inputIndex, outputIndex, Vs, Es, resultHandle, logHandle )
#	resultHandle.write("Initial error: " + str(error) + "\n")

	# Define abbreviations
	n = len(inputIndex)
	Vs = V.shape[0]
	d = V.shape[1]
	t = outputIndex

	# Construct input matrix
	I = np.zeros(shape=(d,n))
	for i in range(0,n,1):
		I[:,i] = V[inputIndex[i]]



	for i in range(0,steps,1):
		# Forward pass
		T = forwardPass(T,I,V,t)


		backPropagate(T,V,stepSize,logHandle)

		error = T.decoder.output.error
		#W = updateWeights( W, stepSize, inputIndex, outputIndex, Vs, Es, resultHandle, logHandle )
		#error = findError( W, stepSize, inputIndex, outputIndex, Vs, Es, resultHandle, logHandle )
		#resultHandle.write("Step " + str(i) + " error: " + str(error) + "\n")

		logHandle.write("Error after step " + str(i) + " is: " + str(error) + "\n")
		print("Error after step " + str(i) + " is: " + str(error))


	resultHandle.write("Error after step " + str(i) + " is: " + str(error) + "\n")
	print("\n\nEXECUTION COMPLETED SUCCESSFULLY\n\n")
	return T





# Loop over corpus
def minimiseTrainingSpace( trans, VM, steps, stepSize, sampleSize, sentences, maximumSentenceLength, vocabulary, resultHandle, logHandle ):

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
		[ inputIndex, outputIndex ] = extractTrainingSample(sampleNumber, vocabulary, sentences, maximumSentenceLength)

		outputIndex = outputIndex[0]
		trans = minimiseTrainingSample(trans,VM,inputIndex,outputIndex,steps,stepSize,resultHandle,logHandle,vocabulary)

	return trans


def main():
	trans = algorithm.transformer()

	# For testing, I assume:
	#	word embedding dimension = 10
	#	vocab size = 100
	# 	sentence length =5
	vocabSize = 100
	wordDimension = 10
	sentenceLength = 5

	# Create abbreviations
	d = wordDimension
	Vs = vocabSize
	L = sentenceLength

	V = initMat(Vs,d)
	I = initMat(d,L)
	W = initMat(L,1)
	inputMatrix = I	
	t = 1

	# Initialise Weights
	trans.decoder.output.init(L,1)
	trans.decoder.feedForward.norm.bias.init(d,L)
	trans.decoder.feedForward.norm.gain.init(d,L)

	# Perform Forward Pass
	[trans,error] = forwardPass(trans, inputMatrix, V, t)

	print("Error is: " + str(error))



def initMat(row,col):

	M = np.zeros(shape=(row,col))
	for i in range(0,row,1):
		for j in range(0,col,1):
			M[i,j] = random.gauss(1,1)
	return M


# A function to backpropagate and update transformer weights
#
# Inputs are:
#	T = a transformer object
#	V = a vocabulary embedding of shape [nxd]
#	stepSize = the step size (a.k.a learning rate) of the update
# Where:
#	n = the number of words in the vocabulary
#	d = the word embedding dimension
# NOTES:
# The steps executed iteratively are:
#	1) find update matrix, passing in the output gradient
#	2) find input  gradient
#	3) store this input as O, the output of the next layer
#	4) repeat (1-3) for the next layer, etc.
#
#	Finally, 5) update all weights
def backPropagate(T,V,stepSize,logfile):

	# FIND UPDATE MATRICES #
	########################

	# Output
	T.decoder.output.findUpdateMatrix(V,1)
	T.decoder.output.findInputGradient(V,1)
	T.decoder.output.logStatus(logfile)


	# FF Norm Bias
	O = T.decoder.output.inputGradient
	T.decoder.feedForward.norm.bias.findUpdateMatrix(O)
	T.decoder.feedForward.norm.bias.findInputGradient(O)
	T.decoder.feedForward.norm.bias.logStatus(logfile)

	# FF Norm Gain
	O = T.decoder.feedForward.norm.bias.inputGradient
	T.decoder.feedForward.norm.gain.findMean()
	T.decoder.feedForward.norm.gain.findVariance()
	T.decoder.feedForward.norm.gain.findUpdateMatrix(O)
	T.decoder.feedForward.norm.gain.findInputGradient(O)
	T.decoder.feedForward.norm.gain.logStatus(logfile)

	# FF Output Bias
	O = T.decoder.feedForward.norm.gain.inputGradient
	T.decoder.feedForward.output.bias.findUpdateMatrix(O)
	T.decoder.feedForward.output.bias.findInputGradient(O)
	T.decoder.feedForward.output.bias.logStatus(logfile)

	# FF Output Weight ReLu
	O = T.decoder.feedForward.output.bias.inputGradient
	T.decoder.feedForward.output.weightReLu.findUpdateMatrix(O)
	T.decoder.feedForward.output.weightReLu.findInputGradient(O)
	T.decoder.feedForward.output.weightReLu.logStatus(logfile)

	# FF Input Bias
	O = T.decoder.feedForward.output.weightReLu.inputGradient
	T.decoder.feedForward.input.bias.findUpdateMatrix(O)
	T.decoder.feedForward.input.bias.findInputGradient(O)
	T.decoder.feedForward.input.bias.logStatus(logfile)

	# FF Input Weight
	O = T.decoder.feedForward.input.bias.inputGradient
	T.decoder.feedForward.input.weight.findUpdateMatrix(O)
	T.decoder.feedForward.input.weight.findInputGradient(O)
	T.decoder.feedForward.input.weight.logStatus(logfile)




	# UPDATE WEIGHTS #
	##################

	# Output
	T.decoder.output.updateWeight(stepSize)

	# FF Norm Bias
	T.decoder.feedForward.norm.bias.updateWeight(stepSize)

	# FF Norm Gain
	T.decoder.feedForward.norm.gain.updateWeight(stepSize)



# A function to execute a forward pass on a transformer
# Inputs are:
#	T = a transformer object
#	I = an input matrix of shape [nxd] - one vector for each word in the sentence
#	V = the vocabulary matrix
#	t = the index of the target word
# Where:
#	n = number of words in the sentence
#	d = the dimension of the word embeddings
# Outputs:
#	returns a transformer object
def forwardPass(T,I,V,t):

	T.decoder.feedForward.input.weight.setInput(I)
	T.decoder.feedForward.input.weight.findOutput()

	I = T.decoder.feedForward.input.weight.output
	T.decoder.feedForward.input.bias.setInput(I)
	T.decoder.feedForward.input.bias.findOutput()

	I = T.decoder.feedForward.input.bias.output
	T.decoder.feedForward.output.weightReLu.setInput(I)
	T.decoder.feedForward.output.weightReLu.findOutput()

	I = T.decoder.feedForward.output.weightReLu.output
	T.decoder.feedForward.output.bias.setInput(I)
	T.decoder.feedForward.output.bias.findOutput()

	I = T.decoder.feedForward.output.bias.output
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

	return T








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
		self.name = "weight"
		# init
		self.weight = np.zeros(shape=(rowNum,colNum))
		self.updateMatrix = np.zeros(shape=(rowNum,colNum))

		for i in range(0,rowNum,1):
			for j in range(0,colNum,1):
				self.weight[i,j] = random.gauss(mu,sigma)

	# Log status
	def logStatus(self,file):
		# Define abbreviations
		I = self.input
		W = self.weight
		O = self.output
		IG = self.inputGradient
		UM = self.updateMatrix

		file.write("Internal parameters for " + self.name + " are:\n")
		file.write("Input values are:\n")
		file.write(str(I) + "\n")
		file.write("Weight values are:\n")
		file.write(str(W) + "\n")
		file.write("Output values are:\n")
		file.write(str(O) + "\n")
		file.write("Input Gradient values are:\n")
		file.write(str(IG) + "\n")
		file.write("Update Matrix values are:\n")
		file.write(str(UM) + "\n\n")

	# Methods
	def findUpdateMatrix(self, futureError):
		# Given the error gradient of all future steps: dE/dF
		# Find the gradient of this weight: dE/dW
		# This will be [dE/dF]*[dF/dW]
		#
		# Set self.updateMatrix accordingly

		# calculate here .....

		self.updateMatrix = futureError

	def findInputGradient(self,outputGradient):
		# Input gradient:
		#	I'_lm = E'_im * W_il

		# Set abbreviations
		I = self.input
		W = self.weight
		OG = outputGradient
		IrowNum = I.shape[0]
		IcolNum = I.shape[1]
		WrowNum = W.shape[0]
		WcolNum = W.shape[1]

		IG = np.zeros(shape=(IrowNum,IcolNum))
		for l in range(0,IrowNum,1):
			for m in range(0,IcolNum,1):
				for i in range(0,WrowNum,1):
					IG[l,m] = IG[l,m] + OG[i,m] * W[i,l]
		self.inputGradient = IG

	def updateWeight(self, learnRate):
		# Use self.updateMatrix to update self.weight
	
		# Define abbreviations
		WrowNum = self.weight.shape[0]
		WcolNum = self.weight.shape[1]
	
		# Update
		for i in range(0,WrowNum,1):
			for j in range(0,WcolNum,1):
				self.weight[i,j] = self.weight[i,j] + learnRate*self.updateMatrix[i,j]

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

	def findOutput(self):
		# Output is:
		#	O_ij = W_ik * I_kj

		# Set abbreviations
		W = self.weight
		I = self.input
		IrowNum = I.shape[0]
		IcolNum = I.shape[1]
		WrowNum = W.shape[0]
		WcolNum = W.shape[1]

		O = np.zeros(shape=(WrowNum,IcolNum))
		for i in range(0,WrowNum,1):
			for j in range(0,IcolNum,1):
				for k in range(0,WcolNum,1):
					O[i,j] = O[i,j] + W[i,k] * I[k,j]
		self.output = O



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
		self.output = affineReLu()
		self.input = affine()


class affineReLu:

	def __init__(self, biasRowNum = 5, biasColNum = 5, weightRowNum= 5, weightColNum = 5):
		self.bias = bias(biasRowNum, biasColNum)
		self.weightReLu = weightReLu(weightRowNum, weightColNum)



class affine:

	def __init__(self, biasRowNum = 5, biasColNum = 5, weightRowNum = 5, weightColNum = 5):
		self.bias = bias(biasRowNum,biasColNum)
		self.weight = weight(weightRowNum,weightColNum)


class norm:

	def __init__(self, rowNum = 5, colNum = 5):
		self.bias = bias(rowNum, colNum)
		self.gain = gain(rowNum, colNum)


class weightToError(weight):

	def __init__(self, rowNum = 5, colNum = 1):
		self.init(rowNum, colNum)
		self.name = "weightToError"

	def setInput(self,I):
		self.input = I

	def findError(self):
		self.error = 1 - np.exp(-self.output)

	def findOutput(self,V,t):
		# Output is the error:
		#	E = -A_t + log( exp( A_j ) * d_j )
		# Where:
		#	A_j = V_jl * I_lm * W_m
		#	    = V_jl * B_l
		#	B_l = I_lm * W_m
		#	  L = exp( A_j ) * d_j
		# And:
		#	d_j = vector of ones

		# Define abbreviations
		I = self.input
		W = self.weight
		IrowNum = I.shape[0]
		IcolNum = I.shape[1]
		WrowNum = W.shape[0]
		WcolNum = W.shape[1]
		VrowNum = V.shape[0]
		VcolNum = V.shape[1]

		B = np.zeros(shape=(IrowNum,1))
		for l in range(0,IrowNum,1):
			for m in range(0,IcolNum,1):
				B[l,0] = B[l,0] + I[l,m] * W[m,0]

		A = np.zeros(shape=(VrowNum,1))
		for j in range(0,VrowNum,1):
			for l in range(0,IrowNum,1):
				A[j,0] = A[j,0] + V[j,l] * B[l,0]

		L = 0
		for j in range(0,VrowNum,1):
			L = L + np.exp( A[j,0] )

		E = -A[t,0] + np.log(L)
		self.output = E


	def findUpdateMatrix(self, V, t):
		# W_k = -V_tl * I_lk + [e^A_n * d_n]^-1 * V_ol * I_lk * exp( A_o )
		#	-G_tk + C^-1 * I_lk * D_l
		#	-G_tk + C^-1 * F_k

		# Where R_i = I_ij * W_j
		#	C_j = e^R_n * V_jn
		#

		# Write contractions implicitly
		# B_l = I_lm * W_m
		# A_j = V_jl * B_l
		# C = exp( A_n ) * d_n
		# D_l = V_ol * exp( A_o )
		# F_k = D_l * I_lk
		# G_tk = V_tl * I_lk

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
		B = np.zeros(shape=(IrowNum,1))
		for l in range(0, IrowNum, 1):
			for m in range(0, IcolNum, 1):
				B[l,0] = I[l,m] * W[m,0]

		A = np.zeros(shape=(VrowNum,1))
		for j in range(0, IrowNum, 1):
			for l in range(0, VcolNum, 1):
				A[j,0] = V[j,l] * B[l,0]

		C = 0
		for n in range(0, VrowNum, 1):
			C = C + np.exp( A[n,0] )

		D = np.zeros(shape=(1,VcolNum))
		for l in range(0,VcolNum,1):
			for o in range(0,VrowNum,1):
				D[0,l] = D[0,l] + V[o,l] * np.exp( A[o,0] )

		F = np.zeros(shape=(1,IcolNum))
		for k in range(0,IcolNum,1):
			for l in range(0,IrowNum,1):
				F[0,k] = F[0,k] + D[0,l] * I[l,k]

		G = np.zeros(shape=(1,IcolNum))
		for k in range(0,IcolNum,1):
			for l in range(0,IrowNum):
				G[0,k] = G[0,k] + V[t,l] * I[l,k]


		self.updateMatrix = np.zeros(shape=(WrowNum,1))
		for k in range(0,WrowNum,1):
			self.updateMatrix[k,0] = -G[0,k] + C**-1 * F[0,k]


	def findInputGradient(self,V,t):
		# Index expression is:
		#	[dE/dI_lm] = -V_tl * W_m + V_sl * W_m * T_sku * exp( V_un * I_no * W_o ) * d_k * [ exp( V_pq * I_qr * W_r ) * d_p ]^-1
		#

		# Now define implicit quantities
		#	A_q = I_qr * W_r
		#	B_p = V_pq * A_q
		#	C = exp( B_p ) * d_p
		#	D_m = exp( B_m )
		#	F_l = V_ul * D_u
		#	G_lm = F_l * W_m

		# Create abbreviation
		I = self.input
		W = self.weight

		IrowNum = I.shape[0]
		IcolNum = I.shape[1]
		WrowNum = W.shape[0]
		WcolNum = W.shape[1]
		VrowNum = V.shape[0]
		VcolNum = V.shape[1]

		# Calculate implicit quantities
		A = np.zeros(shape=(IrowNum,1))
		for q in range(0,IrowNum,1):
			for r in range(0,IcolNum,1):
				A[q,0] = A[q,0] + I[q,r] * W[r,0]

		B = np.zeros(shape=(VrowNum,1))
		for p in range(0,VrowNum,1):
			for q in range(0,VcolNum,1):
				B[p,0] = B[p,0] + V[p,q] * A[q,0]

		C = 0
		for p in range(0,VrowNum,1):
			C = C + np.exp( B[p,0] )

		D = np.zeros(shape=(VrowNum,1))
		for m in range(0,VrowNum,1):
			D[m,0] = np.exp( B[m,0] )

		F = np.zeros(shape=(1,VcolNum))
		for l in range(0,VcolNum,1):
			for u in range(0,VrowNum,1):
				F[0,l] = F[0,l] + V[u,l] * D[u,0]

		G = np.zeros(shape=(VcolNum,WrowNum))
		for l in range(0,VcolNum,1):
			for m in range(0,WrowNum,1):
				G[l,m] = F[0,l] * W[m,0]

		# Putting everything together
		self.inputGradient = np.zeros(shape=(VcolNum,WrowNum))
		for l in range(0,VcolNum,1):
			for m in range(0,WrowNum,1):
				self.inputGradient[l,m] = -V[t,l] * W[m,0] + F[0,l] * C**-1



class bias(weight):

	def __init__(self, rowNum = 5, colNum = 1):
		self.init(rowNum,colNum)
		self.name = "bias"

	def findOutput(self):
		# Output is:
		# 	O_kl = I_kl + B_kl

		# Set abbreviations
		I = self.input
		B = self.weight
		IrowNum = I.shape[0]
		IcolNum = I.shape[1]

		self.output = np.zeros(shape=(IrowNum,IcolNum))
		for k in range(0,IrowNum,1):
			for l in range(0,IcolNum,1):
				self.output[k,l] = I[k,l] + B[k,l]

	def findUpdateMatrix(self,outputGrad):
		# Set abbreviations
		OG = outputGrad
		OGrowNum = OG.shape[0]
		OGcolNum = OG.shape[1]

		self.updateMatrix = np.zeros(shape=(OGrowNum,OGcolNum))
		for i in range(0,OGrowNum,1):
			for j in range(0,OGcolNum,1):
				self.updateMatrix[i,j] = OG[i,j]

	def findInputGradient(self,outputGrad):
		self.inputGradient = outputGrad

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

	def __init__(self, rowNum = 5, colNum = 1):
		self.init(rowNum,colNum)
		self.name = "gain"

	def findOutput(self):
		# Output is:
		#	O_kl = G_kl * [S_kl]^-1 * (I_kl + J_kl - mu_kl)
		# Where:
		#	G_kl = weight
		#	S = variance
		#	mu = mean

		# Set abbreviations
		I = self.input[0]
		J = self.input[1]
		G = self.weight
		S = self.variance
		mu = self.mean

		IrowNum = I.shape[0]
		IcolNum = I.shape[1]

		# Calculate
		self.output = np.zeros(shape=(IrowNum,IcolNum))
		for k in range(0,IrowNum,1):
			for l in range(0,IcolNum,1):
				self.output[k,l] = G[k,l] * S[k,l]**(-1) * (I[k,l] + J[k,l] - mu[k,l])


	def findUpdateMatrix(self, outputGrad):

		I = self.input[0]
		J = self.input[1]
		IrowNum = I.shape[0]
		IcolNum = I.shape[1]
		S = self.variance
		mu = self.mean

		self.updateMatrix = np.zeros(shape=(IrowNum,IcolNum))
		for i in range(0,IrowNum,1):
			for j in range(0,IcolNum,1):
				self.updateMatrix[i,j] = self.updateMatrix[i,j] + S[i,j]**-1 * I[i,j] * outputGrad[i,j]


	def findInputGradient(self, outputGradient):
		# The input gradient equation is:
		#	A_st + B_st + C_st
		# Where:
		#	A_st = (1/d) * [I_st + J_st + mu_st] * sum_i(E'_si * G_si * [S^-3]_si * -[I_st + J_st + mu_st])
		#	B_st = E'_st * G_st * [S^-1]_st
		#	C_st = (1/d) * d_t * sum_i(E'_si * G_si * [S^-1]_si)
		# And:
		#	E' = outputGradient = dE/dO_kl
		#	S = variance
		#	d_k = vector of ones

		# Set abbreviations
		I = self.input[0]
		J = self.input[1]
		IrowNum = I.shape[0]
		IcolNum = I.shape[1]

		G = self.weight
		S = self.variance
		mu = self.mean
		d = IcolNum
		OG = outputGradient

		# NOTE:
		# In my implementation, mean and variance are defined as the sum over
		# the columns of this input matrices.
		# As such, the dimension value, d, is the number of columns of the input

		# Now calculate quantities
		self.inputGradient = np.zeros(shape=(IrowNum,IcolNum))
		A = 0
		B = 0
		for s in range(0,IrowNum,1):
			for t in range(0,IcolNum,1):
				C = OG[s,t] * G[s,t] * S[s,t]**(-1)
				for i in range(0,IcolNum,1):
					A = A + (1/d) * (I[s,t] + J[s,t] - mu[s,t]) * OG[s,i] * G[s,i] * S[s,i]**(-3) * (mu[s,i] - I[s,i] - J[s,i])
					B = B + (1/d) * OG[s,i] * G[s,t] * S[s,i]**(-1)
				self.inputGradient[s,t] = A + B + C

	def setInput(self,I,J):
		self.input = [I,J]

	def findMean(self):
		# Mean is:
		#	M_ij = (1/d) * [ I_ik + J_ik ] * d_k * d_j
		# Where d is the number of dimensions of I - that is, the col number

		I = self.input[0]
		J = self.input[1]
		IrowNum = I.shape[0]
		IcolNum = I.shape[1]
		d = IcolNum

		sums = np.zeros(shape=(IrowNum,1))
		means = np.zeros(shape=(IrowNum,1))
		for i in range(0,IrowNum,1):
			for k in range(0,IcolNum,1):
				sums[i,0] = sums[i,0] + ( I[i,k] + J[i,k] )
			means[i,0] = 1/d * sums[i,0]

		self.mean = np.zeros(shape=(IrowNum,IcolNum))
		for i in range(0,IrowNum,1):
			for j in range(0,IcolNum,1):
				self.mean[i,j] = means[i,0]

	def findVariance(self):
		# Variance is:
		#	[ (1/d) * [ I_ik + J_ik - mu_ik ]^2 * d_k ]^(1/2) * d_j


		I = self.input[0]
		J = self.input[1]
		mu = self.mean
		IrowNum = I.shape[0]
		IcolNum = I.shape[1]
		d = IcolNum

		sums = np.zeros(shape=(IrowNum,1))
		vars = np.zeros(shape=(IrowNum,1))
		for i in range(0,IrowNum,1):
			for k in range(0,IcolNum,1):
				sums[i,0] = sums[i,0] + ( I[i,k] + J[i,k] - mu[i,k] )**2
			vars[i,0] = (1/d * sums[i,0])**(1/2)

		self.variance = np.zeros(shape=(IrowNum,IcolNum))
		for i in range(0,IrowNum,1):
			for j in range(0,IcolNum,1):
				self.variance[i,j] = vars[i,0]


class weightReLu(weight):

	def __init__(self, rowNum = 5, colNum = 5):
		self.init(rowNum,colNum)
		self.name = "weightReLu"

	def findInputGradient(self,outputGradient):
		# Input Gradient is:
		#	IF I_lm < 0 THEN: I'_lm = 0
		#	IF I_lm > 0 THEN: I'_lm = E'_im * W_il
		# Where:
		#	I_lm is the input
		#	I'_lm is the input gradient

		# Define abbreviations
		I = self.input
		W = self.weight
		OG = outputGradient
		IrowNum = I.shape[0]
		IcolNum = I.shape[1]
		WrowNum = W.shape[0]
		WcolNum = W.shape[1]

		self.inputGradient = np.zeros(shape=(IrowNum,IcolNum))
		for l in range(0,IrowNum,1):
			for m in range(0,IcolNum,1):
				for i in range(0,WrowNum,1):
					if( I[l,m] > 0 ):
						self.inputGradient[l,m] = OG[i,m] * W[i,l]


	def findUpdateMatrix(self,outputGradient):
		# Update matrix is:
		#	M_lm = E'_lj * f_mj( I_ab )
		# Where:
		#	f_mj is the ReLu function

		# Define abbreviations
		I = self.input
		W = self.weight
		OG = outputGradient
		IrowNum = I.shape[0]
		IcolNum = I.shape[1]
		WrowNum = W.shape[0]
		WcolNum = W.shape[1]

		UM = np.zeros(shape=(WrowNum,WcolNum))
		for l in range(0,WrowNum,1):
			for m in range(0,WcolNum,1):
				for j in range(0,IcolNum,1):
					if( I[m,j] > 0 ):
						UM[l,m] = UM[l,m] + OG[l,j] * I[m,j]
		self.updateMatrix = UM


	def findOutput(self):
		# Output is:
		#	O_ij = W_ik * f_kj( I_ab )
		# Where:
		#	f_kj is the ReLu function acting on I_ab

		# Define abbreviations
		W = self.weight
		I = self.input
		WrowNum = W.shape[0]
		WcolNum = W.shape[1]
		IrowNum = I.shape[0]
		IcolNum = I.shape[1]

		O = np.zeros(shape=(WrowNum,IcolNum))
		for i in range(0,WrowNum,1):
			for j in range(0,IcolNum,1):
				for k in range(0,WcolNum,1):
					if( I[k,j] > 0 ):
						O[i,j] = O[i,j] + W[i,k] * I[k,j]
		self.output = O


class query(weight):
	def __init__(self, rowNum = 5, colNum = 5):
		self.init(rowNum, colNum)
		self.name = "query"


class key(weight):
	def __init__(self, rowNum = 5, colNum = 5):
		self.init(rowNum, colNum)
		self.name = "key"


class value(weight):
	def __init__(self, rowNum = 5, colNum = 5):
		self.init(rowNum, colNum)
		self.name = "value"

	def logStatus(self,logHandle):
		self.logStatus(logHandle)

