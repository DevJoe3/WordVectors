# Required libraries
import numpy as np
from numpy import exp
import random
import ipdb as db
from time import time


def showTime():

	# Add daylight savings hour
	UTC = 1

	# Find current locale time
	unixSeconds = time()
	unixDays = (((unixSeconds / 60) / 60) / 24)

	averageDaysPerYear = 365.25

	secsPerDay = 60*60*24


	yearsSinceEpoch = unixDays / averageDaysPerYear

	floorOfYears = np.floor(yearsSinceEpoch)

	# The number of seconds elapsed at the start of this year
	# For years not on a leap year, this is an overestimate by 1/4 of a day (for each year) 
	secsAtStartOfAverageYear = floorOfYears * averageDaysPerYear * secsPerDay

	# Now, find how close we are to a leap year
	leapRatio = (floorOfYears+2)/4 - np.floor( (floorOfYears+2)/4 )

	# Now, remove 1/4 of a day for each leap value
	secsAtStartOfYear = secsAtStartOfAverageYear - leapRatio*secsPerDay

	# Now, find seconds elapsed this year
	secondsThisYear = unixSeconds - secsAtStartOfYear

	# Now, find days this year
	daysThisYear = (((secondsThisYear/60)/60)/24)

	# Define days per month for non leap years
	if( leapRatio != 0 ):
		daysPerMonth = [31,28,31,30,31,30,31,31,30,31,30,31]
	else:
		daysPerMonth = [31,29,31,30,31,30,31,31,30,31,30,31]

	months = ["January","February","March","April","May","June","July","August","September","October","November","December"]

	# Find current Month for non leap years
	daysPassed = 0
	monthIndex = 0
	for i in range(0,12,1):
		if( daysThisYear < daysPassed + daysPerMonth[i] ):
			monthIndex = i
			daysThisMonth = daysThisYear - daysPassed
			break
		else:
			daysPassed = daysPassed + daysPerMonth[i]

	hours = (daysThisMonth-5)*24
	mins = (hours - np.floor(hours))*60

	hours = int(hours) + UTC
	mins = int(mins)

	if( mins < 10 ):
		mins = "0" + str(mins)
	else:
		mins = str(mins)


	timeString = str(int(daysThisMonth)) + " " + months[monthIndex] + " " + str(int(1970+floorOfYears)) + " ---- " + str(int(hours)) + ":" + mins

	return timeString
