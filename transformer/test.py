import transformer.algorithm as t
import numpy as np
import random
import ipdb as db

def main():
	trans = t.transformer()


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

	# Perform forward pass
	forwardPass(trans, inputMatrix)
	trans.decoder.feedForward.norm.gain.setInput(I)
	trans.decoder.feedForward.norm.gain






	# Output
	trans.decoder.output.init(L,1)
	trans.decoder.output.findUpdateMatrix(V,1)
	trans.decoder.output.findInputGradient(V,1)

	# FF Norm Bias
	I = initMat(d,L)
	O = trans.decoder.output.inputGradient
	trans.decoder.feedForward.norm.bias.init(d,L)
	trans.decoder.feedForward.norm.bias.setInput(I)
	trans.decoder.feedForward.norm.bias.findUpdateMatrix(O)
	trans.decoder.feedForward.norm.bias.findInputGradient(O)

	# FF Norm Gain
	I = initMat(d,L)
	O = trans.decoder.feedForward.norm.bias.inputGradient
	trans.decoder.feedForward.norm.gain.init(d,L)
	trans.decoder.feedForward.norm.gain.setInput(I,I)
	trans.decoder.feedForward.norm.gain.findMean()
	trans.decoder.feedForward.norm.gain.findVariance()
	trans.decoder.feedForward.norm.gain.findUpdateMatrix(O)
	trans.decoder.feedForward.norm.gain.findInputGradient(O)



	db.set_trace()



def initMat(row,col):

	M = np.zeros(shape=(row,col))
	for i in range(0,row,1):
		for j in range(0,col,1):
			M[i,j] = random.gauss(1,1)
	return M

def forwardPass

main()

