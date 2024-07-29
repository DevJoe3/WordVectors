# This is a rough attempt to code the general structure of
# the word2vec algorithm


# Required libraries
import numpy as np
import numpy.linalg as la
import random

# Set parameters
################

vocabulary = ["my","name","is","Bob"] # In practice, this will be imported

vocabularySize = 10

embeddingSize = 5





# Create abbreviations
V = vocabulary
Vs = vocabularySize
Es = embeddingSize



# Initialise variables
######################

W = np.zeros(shape=(Vs,Es))


Mean = 0
Variance = 10

# Initialise weight matrix 
for i in range(0,Vs,1):
	for j in range(0,Es,1):
		W[i,j] = random.gauss( Mean, Variance )




def main():
	inputIndex = 1
	output = [1,2,3,4]
	findError(inputIndex,output,W)


main()




# Algorithm
###########


# Pass in the dimension of the embedding space, D
#
# Pass in the size on the vocabulary, V
#
# Pass in the context window size, C
#
# Pass in a 1-hot word, of dimension 1xV, call this the input
# Pass in the index of the input word, a scalar, call this inputIndex
#
# Pass in an array of 1-hot context words, of dimension DxC, call this the output
# Pass in the index of each context word, an array of scalars, dimension 1xC
#
# Pass in the weight matrix, of dimension VxD - the rows/columns of this matrix are the
# vectorial representations of each word, call this w
#
def findError( inputIndex, output, w ):

	# Convert 1-hot input index to an embedded vector
	#
	# Notes: This is quicker than performing mat mul of [input]x[w]
	#
	embeddedInput = w[inputIndex,:]
	print(embeddedInput)

	# Find the distance between the input and all vocabulary words
	# This is the inner product between two words
	# This is achieved by computing [word]x[w]
	#
	# Notes: This can be improved by use of negative sampling
	# This requires setting a criteria and only finding distances between
	# words matching this criteria. For example, those far from our input
	#
	for i in range(0, Vs, 1):
		overlaps[i] = la.dot(W[i,:],embeddedInput);


	# Normalise the distances so they are probabilities
	#
	# Use the exponential normalisation method
	#
	# First, compute the normalisation constant
	#
	#normConstant = sum( exp( overlaps[:] ) )

	# Next, find the probabilities of our context words:
	#
	#for( each context word ):
	#	contextProbabilities[i] = overlaps[i]/normConstant



	# Convert the probability set to a scalar we can use as an error value
	# Achieve this by summing all context probabilities
	#
	#error = 1 - sum( contextProbabilities[:] )
	
	#END




# Pass in a weight matrix, w, of dimension [V]x[D]
#
# Pass in a scalar error, e
#
# Pass in a scalar step size, dw, this is the learning rate
#
def updateWeights( W, e, dw, inputIndex ):

	# Derivation of dE/dW for reference:
	#
	# Relationships required for back-prop derivation
	# E = 1 - sum(CP_i)
	# CP_i = exp( d_i )/sum( exp( d_j ) )
	# d_i = W_ij * I_j
	#
	# Derivative is then:
	# dE/dW_ij
	# = [dE/dCP_i]*[dCP_i/dW_jk]
	# = [dE/dCP_i]*[dCP_i/dd_j]*[dd_j/dW_kl]
	# We are now free of implicit derivatives
	#
	# Calculating derivatives:
	# [dE/dCP_i]*[dCP_i/dd_j]*[dd_j/dW_kl]
	# Vector: [dE/dCP_i] = -CP_i
	# Matrix: [dCP_i/dd_i] = (1/sum( exp( d_j ) ))*[d/dd_i]*(exp( d_i )) + (exp( d_i ))*[d/dd_i]*(1/sum( exp( d_j ) ))
	#
	# ...
	#
	# I completed the derivation on paper


	# The weight update equation is:
	# dW_ij = N^2 * C_k * I_l * [ M - C_k ]
	#
	# Where:
	# d_i = W_ij * I_j
	# C_i = exp[d_i]
	# N = [sum( C_i )]^-1
	# M = N * sum( C_i^2 )
	#

	# Find d_i
	#d_i = inner_product( W[inputVec], W[i] )

	# Find C_i
	#C_i = exp( d_i )

	# Find N
	#N = sum( C_i )^-1

	# Find M
	#M = N * sum( C_i^2 )

	# Find update amount
	#dW_ij = N^2 * C_k * I_l * [ M - C_k ]

	# Update weight matrix
	#W_ij = W_ij + dW_ij





