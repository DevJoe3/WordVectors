import transformer.algorithm as algorithm
import numpy as np
import random
import ipdb as db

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



	db.set_trace()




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

