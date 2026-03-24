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
    // Testing the given example
    LUSolver lu_solver;
    unsigned n=3;
    DoubleVector vector(n);
    SquareDoubleMatrix matrix(n);
    double alpha=4.0;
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
    filename="lu_soln.dat";
    try
    {
        DoubleVector soln=lu_solver.solve(matrix,vector);
        soln.output(filename);
    }
    catch(const std::runtime_error& error)
    {
        std::cout << "    Caught error:\n\n        "
                  << error.what() << std::endl;
    }

    // Making column 1 and 2 identical
    for (unsigned i=0;i<n;i++)
    {
        matrix(i,1)=matrix(i,0);
    }
    filename="matrix_two_col_identical.dat";
    matrix.output(filename);
    filename="new_lu_soln.dat";
    try
    {
        DoubleVector new_soln=lu_solver.solve(matrix,vector);
        new_soln.output(filename);
    }
    catch(const std::runtime_error& error)
    {
        std::cout << "    Caught error:\n\n        "
                  << error.what() << std::endl;
    }

    // Making column 2 a scalar multiple of column 1
    for (unsigned i=0;i<n;i++)
    {
        matrix(i,1)=2.0*matrix(i,0);
    }
    filename="matrix_scalar_multiple.dat";
    matrix.output(filename);
    filename="new_lu_soln3.dat";
    try
    {
        DoubleVector new_soln3=lu_solver.solve(matrix,vector);
        new_soln3.output(filename);
    }
    catch(const std::runtime_error& error)
    {
        std::cout << "    Caught error:\n\n        "
                  << error.what() << std::endl;
    }


     // Making column 1, 2 and 3 identical
    for (unsigned i=0;i<n;i++)
    {
        matrix(i,2)=matrix(i,0);
    }
    filename="matrix_three_col_identical.dat";
    matrix.output(filename);
    filename="new_lu_soln2.dat";
    try
    {
        DoubleVector new_soln2=lu_solver.solve(matrix,vector);
        new_soln2.output(filename);
    }
    catch(const std::runtime_error& error)
    {
        std::cout << "    Caught error:\n\n        "
                  << error.what() << std::endl;
    }

    // Making ONLY column 1 and 3 identical
    for (unsigned i=0;i<n;i++)
    {
        matrix(i,2)=matrix(i,0);
    }
    matrix(0,1)=-1.0;
    matrix(1,1)=4.0;
    matrix(2,1)=-1.0;
    filename="matrix_one_three_col_identical.dat";
    matrix.output(filename);
    filename="matrix_one_three_col_identical_soln.dat";
    try
    {
        DoubleVector matrix_one_three_col_identical_soln=lu_solver.solve(matrix,vector);
        matrix_one_three_col_identical_soln.output(filename);
    }
    catch(const std::runtime_error& error)
    {
        std::cout << "    Caught error:\n\n        "
                  << error.what() << std::endl;
    }

    // Testung zero matrix with zero vector
    for (unsigned i=0;i<n;i++)
    {
        vector[i]=0.0;
        for (unsigned j=0;j<n;j++)
        {
            matrix(i,j)=0.0;
        }
    }
    filename="zero_matrix_soln.dat";
    try
    {
        DoubleVector zero_matrix_soln=lu_solver.solve(matrix,vector);
        zero_matrix_soln.output(filename);
    }
    catch(const std::runtime_error& error)
    {
        std::cout << "    Caught error:\n\n        "
                  << error.what() << std::endl;
    }

    // Testung zero matrix (with diagonal 1s)
    for (unsigned i=0;i<n;i++)
    {
        vector[i]=140.0;
        for (unsigned j=0;j<n;j++)
        {
            if (i==j)
            {
                matrix(i,j)=1.0;
            }
            else
            {
                matrix(i,j)=0.0;
            }
        }
    }
    filename="zero_matrix_diag_1s_soln.dat";
    try
    {
        DoubleVector zero_matrix_diag_1s_soln=lu_solver.solve(matrix,vector);
        zero_matrix_diag_1s_soln.output(filename);
    }
    catch(const std::runtime_error& error)
    {
        std::cout << "    Caught error:\n\n        "
                  << error.what() << std::endl;
    }
}