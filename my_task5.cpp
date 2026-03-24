#include<iostream>
#include<chrono>

// Catch any floating point exceptions
#include<fenv.h>
#include "dense_linear_algebra.h"
#include "project1_iterative.h"

// Use all the objects from the namespace
using namespace BasicDenseLinearAlgebra;

int main()
{
    JacobiSolver jacobi_solver;
    double alpha=2.5;
    unsigned n=3;
    DoubleVector vector(n);
    SquareDoubleMatrix matrix(n);  
    IterativeLinearSolver* iter_solver_pt = new JacobiSolver;
    DoubleVector x(n);
    iter_solver_pt->tol()=10e-10;
    iter_solver_pt->max_iter()=1;  
    for (unsigned i=0;i<n;i++)
    {
        for (unsigned j=0;j<n;j++)
        {
            if (i==j)
            {
                matrix(i,j)=alpha;
            }
            else if (i==j+1 || j==i+1)
            {
                matrix(i,j)=-1.0;
            }
            else
            {
                matrix(i,j)=0.0;
            }
        }
    }
    std::string filename="matrix.dat";
    matrix.output(filename);
    for (unsigned i=0;i<n;i++)
    {
        if (i==0 || i==n-1)
        {
            vector[i]=alpha-1.0;
        }
        else
        {
            vector[i]=alpha-2.0;
        }
    }
    filename="vector.dat";
    vector.output(filename);
    filename="jacobi_soln.dat";
    try
    {
        x=solver_pt−>solve (matrix,vector) ;
        x.output(filename);
        // Number of iterations outputted directly in header file
    }
    catch(const std::runtime_error& error)
    {
        std::cout << "    Caught error:\n\n        "
                  << error.what() << std::endl;
    }
}