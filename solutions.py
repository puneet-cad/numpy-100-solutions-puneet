#Solutions on Main Branch
# Solutions on Feature Branch
# 1. importing package
import numpy as np
# 2. Print the numpy version and the configuration 
print("numpy version:",np.__version__)
# 3. Create a null vector of size 10 
a=np.zeros(10)
# 4. How to find the memory size of any array
print(a.shape)
# 5. How to get the documentation of the numpy add function from the command line? 
print("Documentation of np.add:")
print(np.info(np.add))
# 6. Create a null vector of size 10 but the fifth value which is 1
a=np.zeros(10)
a[4]=1
#7.Create a vector with values ranging from 10 to 49
b=np.arange(10,50) #stop vlalue is exclusive, so it will create values from 10 to 49
#8 Reverse a vector (first element becomes last)
b=b[::-1]
#9 Create a 3x3 matrix with values ranging from 0 to 8
c=np.arange(0,9).reshape(3,3) #reshape(n,m) converts n*m values into m rows and n columns
#10 Find indices of non-zero elements from [1,2,0,0,4,0]
d=np.array([1,2,0,0,4,0])
for i in range(len(d)):
    if d[i]!=0:
        print("indices of non zero elements:",i)
#11 Create a 3x3 identity matrix
e=np.eye(3) #eye(n) creates an identity matrix of size n*n
#12 Create a 3x3x3 array with random values     
f=np.random.random((3,3,3)) 
#13 Create a 10x10 array with random values and find the minimum and maximum values   
g=np.random.random((10,10))
print("minimum value:",g.min())
print("maximum value:",g.max())
#14 Create a random vector of size 30 and find the mean value
h=np.random.random(30)
print("mean value:",h.mean())
#15 Create a 2d array with 1 on the border and 0 inside
i=np.ones((3,3))
i[1,1]=0
#15 soution 2
j=np.ones((5,5))
j[1:-1,1:4]=0
#16. How to add a border (filled with 0's) around an existing array?
k=np.ones((3,3))
k=np.pad(k, pad_width=1)
'''if want to add border of 2's then use the following code
k=np.pad(k, pad_width=1, mode='constant', constant_values=2)'''
#17. What is the result of the following expression?
'''python
0 * np.nan
np.nan == np.nan
np.inf > np.nan
np.nan - np.nan
np.nan in set([np.nan])
0.3 == 3 * 0.1'''

'''the output of the above expression is:
nan
False
False as nan is not comparable and it can be any number so hence not compare with infinity
nan
True as nan is a member of the set
False as 0.3 is not equal to 0.3 due to floating point precision'''
#18. Create a 5x5 matrix with values 1,2,3,4 just below the diagonal
l=np.diag([1,2,3,4],k=-1) #k=-1 means below the diagonal, k=0 means on the diagonal and k=1 means above the diagonal
'''k = 0 → main diagonal
k = 1 → one step above diagonal
k = 2 → two steps above
k = -1 → one step below diagonal
k = -2 → two steps below diagonal'''
#19. Create a 8x8 matrix and fill it with a checkerboard pattern
m=np.zeros((8,8))
m[1::2,::2]=1
m[::2,1::2]=1       
'''the above code means that for every second row starting from index 1, fill every second column starting from index 0 with 1 and for every second row starting from index 0, fill every second column starting from index 1 with 1'''
#20. Consider a (6,7,8) shape array, what is the index (x,y,z) of the 100th element?
'''the answer is '(1,5,4)' as the first dimension has 6 elements, the second dimension has 7 elements and the third dimension has 8 elements. So the total number of elements in the array is 6*7*8=336. The 100th element will be in the second dimension as 100//(6*8)=1 and the remainder will be in the third dimension as 100%(6*8)=4. So the index of the 100th element is (1,5,4)
here (x,y,z) means (dimension1, dimension2, dimension3)
we can understand it like :
it has 6 layers
       each layer has 7 rows
       each row has 8 columns
so the 100th element will be in the second layer, 5th row and'''
#21. Create a checkerboard 8x8 matrix using the tile function
matrix=np.tile(np.array([[0,1],[1,0]]),(4,4)) #tile function repeats the input array in the specified shape
print("checkerboard matrix using tile function:\n",matrix)
'''here (4,4) tells that
4 row repeats
4 column repeats
so the final shape of the matrix will be 8x8
np.tile(array, (r, c))
new shape becomes (m*r, n*c) where m and n are the shape of the input array'''
#22. Normalize a 5x5 random matrix
'''What is normalization?
in normalization, we scale the values of a matrix to a specific range, typically [0, 1] or [-1, 1]. 
This is done to ensure that the data has a consistent scale, 
which can be important for various machine learning algorithms and statistical analyses. 
Normalization can help improve the performance and convergence of algorithms by preventing features with larger ranges from dominating those with smaller ranges.'''
normal=np.random.random((5,5))
normal=(normal-normal.min())/(normal.max()-normal.min())
'''Many Machine Learning algorithms work better when data is on a similar scale.

That's why normalization is common in:

Data Science
Machine Learning
Deep Learning
Minimum value → 0
Maximum value → 1
Everything else → between 0 and 1
normalized = (x - min)/(max - min)'''
#23 Create a custom dtype that describes a color as four unsigned bytes (RGBA)
color_dtype = np.dtype([('R', np.ubyte), ('G', np.ubyte), ('B', np.ubyte), ('A', np.ubyte)])
'''we can use np.ubyte or np.uint8 for unsigned byte, both are same, it can store values from 0 to 255
we can use above code as
c = np.array([
    (255,0,0,255)
], dtype=color)'''
#24. Multiply a 5x3 matrix by a 3x2 matrix (real matrix product)
a=np.random.random((5,3))
b=np.random.random((3,2))
result=np.dot(a,b) 
print("result of multiplying a 5x3 matrix by a 3x2 matrix:\n",result)
#25. Given a 1D array, negate all elements which are between 3 and 8, in place.
arr=np.array([1, 2, 3, 4, 5, 6, 7, 8, 9])
arr[(arr > 3) & (arr < 8)] *= -1    
print("negated elements between 3 and 8:",arr)
'''here we used arr instead of arr[i] because Numpy works with whole arrays at once, 
so we can use boolean indexing to select the elements we want to negate. 
The condition (arr > 3) & (arr < 8) creates a boolean array that is True for elements between 3 and 8, 
and False otherwise. We then use this boolean array to index into arr and multiply the selected elements by -1 in place.'''

#26. What is the output of the following script?
'''python
print(sum(range(5),-1)) here -1 is in python its used as the starting value .
from numpy import * #this imports all the functions from numpy into the current namespace, so we can use them without prefixing them with np.
print(sum(range(5),-1)) # here -1 is axis, so it will sum the elements of the array along the specified axis. Since the array is 1D, it will sum all the elements and return a scalar value. The output will be 10.
'''
# output of #26 is 
# 9
#1o
#27. Consider an integer vector Z, which of these expressions are legal?
'''
python
Z**Z -->legal  #because in numpy, the power operator (**) is defined for integer arrays, so Z**Z is a valid operation that raises each element of Z to the power of itself.
2 << Z >> 2 --> legal  # because, 2<<z means [2<<0, 2<<1, 2<<2, 2<<3, 2<<4] = [2,4,8,16,32] and then [2,4,8,16,32]>>2 = [0,1,2,4,8]
Z <- Z  -->legal #because Z<-Z means [0<0,1<-1,2<-2,3<-3,4<-4] = [False,False,False,False,False] which is a valid boolean array.
1j*Z -->legal #because 1j*Z means [0j*0,1j*1,2j*2,3j*3,4j*4] = [0j,1j,4j,9j,16j] which is a valid complex array.
Z/1/1 -->legal # because Z/1/1 means [0/1/1,1/1/1,2/1/1,3/1/1,4/1/1] = [0.0, 1.0, 2.0, 3.0, 4.0] which is a valid float array.
Z<Z>Z -->illegal  #because python needs one true or false.
'''
#28. What are the result of the following expressions?
'''python
np.array(0) / np.array(0)
np.array(0) // np.array(0)
np.array([np.nan]).astype(int).astype(float)
'''
#output of #28 is
'''
error: invalid value encountered in true_divide
error: invalid value encountered in floor_divide

'''
#29 . How to round away from zero a float array ?
z = np.array([1.2, -1.7, 2.5, -2.5])
result = np.copysign(np.ceil(np.abs(z)), z)  #1.np.abs(z) give absoulute value of z. 2.np.ceil() means go up to nest integer. 3. np.copysign() means copy the sign of z to the result of np.ceil(np.abs(z))
print(result)
#30. How to find common values between two arrays?
a = np.array([1, 2, 3, 4, 5])
b = np.array([4, 5, 6, 7, 8])
common_values = np.intersect1d(a, b)  #here np.intersect1d() function returns the sorted unique values that are in both of the input arrays.
print("common values between two arrays:", common_values)   

#31. How to ignore all numpy warnings (not recommended)?
import warnings
warnings.filterwarnings('ignore')  #this will ignore all the warnings in the code, but it is not recommended to ignore warnings as they can indicate potential issues in the code that may lead to unexpected behavior or errors. It is better to address the warnings and fix the underlying issues in the code
#32. Is the following expressions true?
'''np.sqrt(-1) == np.emath.sqrt(-1)'''
'''output of #32 is False because np.sqrt(-1) returns nan (not a number) as the square root of a negative number is not defined in the real number system, while np.emath.sqrt(-1) returns 1j (the imaginary unit) as it is defined in the complex number system. Therefore, the two expressions are not equal and the output is False.'''
#33. How to get the dates of yesterday, today and tomorrow?
today = np.datetime64('today', 'D')  #np.datetime64('today', 'D') returns the current date in the format of YYYY-MM-DD. The 'D' argument specifies that we want the date in days. 
yesterday = today - np.timedelta64(1, 'D')  #np.timedelta64(1, 'D') creates a time delta of 1 day, which is subtracted from today to get yesterday's date.
tomorrow = today + np.timedelta64(1, 'D')  #np.timedelta64(1, 'D') creates a time delta of 1 day, which is added to today to get tomorrow's date
print("yesterday:", yesterday)
print("today:", today)      
print("tomorrow:", tomorrow)    
#34. How to get all the dates corresponding to the month of July 2016?
july_2016 = np.arange('2016-07', '2016-08', dtype='datetime64[D]')  #np.arange('2016-07', '2016-08', dtype='datetime64[D]') creates an array of dates starting from July 1, 2016 to July 31, 2016 (inclusive) with a step of 1 day. The 'D' argument specifies that we want the dates in days.
print("all the dates corresponding to the month of July 2016:", july_2016)      

#35. How to compute ((A+B)*(-A/2)) in place (without copy)?
C=np.empty((3,3))  #np.empty((3,3)) creates an empty array of shape (3,3) without initializing its values. It is used here to store the result of the computation in place without creating a new array.
A = np.ones((3,3))
B = np.ones((3,3))*2 # here *2 means multiply each element of the array by 2
np.add(A, B, out=C)  #np.add(A, B, out=B) adds A and B and stores the result in C, effectively updating C in place.
np.multiply(C, -A/2, out=C)  #np.multiply(C, -A/2, out=C) multiplies C by -A/2 and stores the result in C, effectively updating C in place.
print("result of ((A+B)*(-A/2)) in place:", C)  


#36. Extract the integer part of a random array using 4 different methods
arr = np.random.rand(5) * 10  #np.random.rand(5) generates an array of 5 random numbers between 0 and 1, which is then multiplied by 10 to scale the values to the range [0, 10).
method1 = np.floor(arr)  #np.floor(arr) returns the largest integer less than or equal to each element in arr, effectively extracting the integer part.
method2 = np.ceil(arr) - 1  #np.ceil(arr) returns the smallest integer greater than or equal to each element in arr, and subtracting 1 gives the integer part.
method3 = arr.astype(int)  #arr.astype(int) converts the elements of arr to integers, effectively extracting the integer part.
method4 = np.trunc(arr)  #np.trunc(arr) returns the integer part  

#37. Create a 5x5 matrix with row values ranging from 0 to 4
matrix = np.zeros((5, 5))  #np.zeros((5, 5)) creates a 5x5 matrix filled with zeros.
matrix += np.arange(5) # here we used broadcasting to add the values of np.arange(5) to each row of the matrix, effectively creating a matrix with row values ranging from 0 to 4.

#38. consider a generator function that generates 10 integers and use it to build an array
def generator():
    for i in range(10):
        yield i  #yield is used to return a value from the generator function and pause its execution, allowing it to be resumed later.
arr = np.fromiter(generator(), dtype=int)  #np.fromiter(generator(), dtype=int) creates an array from the values generated by the generator function, with the specified data type of int   

#39. Create a vector of size 10 with values ranging from 0 to 1, both excluded
vector = np.linspace(0, 1, 12)[1:-1]  #np.linspace(0, 1, 12) generates 12 evenly spaced values between 0 and 1, and [1:-1] slices the array to exclude the first and last values.

#40. Create a random vector of size 10 and sort it
random_vector = np.random.rand(10)  #np.random.rand(10) generates a random vector of size 10 with values between 0 and 1.
sorted_vector = np.sort (random_vector)  #np.sort(random_vector) sorts the random vector in ascending order and returns the sorted array.       
