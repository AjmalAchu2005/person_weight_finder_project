import pandas as pd
import sklearn.linear_model as lm

mydata = pd.read_csv("weight_predict_real.csv")
x = mydata[["height", "age", "bmi", "muscle_mass", "body_fat"]]
y = mydata[["weight"]]

print(mydata)

model = lm.LinearRegression()
model.fit(x, y)

getheight = float(input("Enter height:"))
getage = float(input("Enter age:"))
getbmi = float(input("Enter bmi:"))
getmuscle_mass = float(input("Enter muscle mass of the person:"))
getbody_fat = float(input("Enter the body fat of the person:"))

print(model.predict([[getheight, getage, getbmi, getmuscle_mass, getbody_fat]]))
