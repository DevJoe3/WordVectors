import re
import ipdb as db

# Return an array of words
def loadCorpus( inputFile, wordAmount ):
	file = open(inputFile)

	# Initialise array for storage
	words = []

	# Loop over all words
	# Set offset for column headings
	offset = 5
	columnNumber = 3
	for i in range(0, wordAmount, 1):
	
		# Grab the current line
		line = file.readlines(1)
		
		# Do nothing until offset reached
		if( i >= offset):

			# Split the current line on tabs (\t)
			lineColumns = re.split(r'\t+',line)
			db.set_trace()		
			# Pick the required column
			words.append(lineColumns[columnNumber][0])

	file.close()
	return words
