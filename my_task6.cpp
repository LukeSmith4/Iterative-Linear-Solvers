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
    LUSolver lu_solver;
    double alpha=4.0;
    for (unsigned n=1;n<=100;n++)
    {
        DoubleVector vector(n);
        SquareDoubleMatrix matrix(n);    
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
        // Test the solution
        try
        {
            auto start=std::chrono::steady_clock::now(); // Start timer
            DoubleVector jacobi_soln=jacobi_solver.solve(matrix,vector); // Solve
            auto end=std::chrono::steady_clock::now(); // Time it
            std::chrono::duration<double> jacobi_elapsed_seconds = end - start;
            jacobi_soln.output(filename);
            start=std::chrono::steady_clock::now(); // Start timer
            DoubleVector lu_soln=lu_solver.solve(matrix,vector); // Solve
            end=std::chrono::steady_clock::now(); // Time it
            std::chrono::duration<double> lu_elapsed_seconds = end - start;
            std::cout << n << " " << jacobi_elapsed_seconds.count() << " " << lu_elapsed_seconds.count() << std::endl;
            filename="lu_soln.dat";
            lu_soln.output(filename);
        }
        catch(const std::runtime_error& error)
        {
            std::cout << "    Caught error:\n\n        "
                    << error.what() << std::endl;
        }

    }
}