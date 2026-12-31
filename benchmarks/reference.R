# Base R cyclic coordinate descent, using the same CSC slices and tolerance.
f <- file(commandArgs(TRUE)[1], "rb")
ints <- function(n) readBin(f, integer(), n, endian="little")
n <- ints(1)
p <- ints(1)
ptr <- ints(p+1)
row <- ints(ptr[p+1])+1L
x <- readBin(f, numeric(), length(row), endian="little")
y <- readBin(f, numeric(), n, endian="little")
close(f)
blocks <- lapply(seq_len(p), function(j) ptr[j]+seq_len(ptr[j+1]-ptr[j]))
idx <- lapply(blocks, function(i) row[i])
val <- lapply(blocks, function(i) x[i])
fit <- function() {
    h <- pmax(vapply(val,function(v) sum(v*v),0.0)/n,1e-14)
    r <- y
    b <- numeric(p)
    for(iter in 1:20000) {
        delta <- 0
        for(j in seq_len(p)) {
            i <- idx[[j]]
            v <- val[[j]]
            z <- b[j]*h[j]+sum(v*r[i])/n
            new <- sign(z)*max(abs(z)-0.00015,0)/(h[j]+0.00045)
            d <- new-b[j]
            if(d!=0) r[i] <- r[i]-v*d
            b[j] <- new
            delta <- max(delta,abs(d))
        }
        if(delta<=1e-12) return(list(iter,b))
    }
    stop("no convergence")
}
for(run in 0:9){
    t <- proc.time()[3]
    result <- fit()
    elapsed <- proc.time()[3]-t
    if(run>0) cat(sprintf("%.12g %d [%s]\n",elapsed,result[[1]],paste(sprintf("%.17g",result[[2]]),collapse=",")))
}
