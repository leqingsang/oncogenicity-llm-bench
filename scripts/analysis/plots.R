# Summary plots for independent review, with no extra R packages.
source("scripts/analysis/benchmark.R")
source("scripts/analysis/agreement.R", local=new.env())
pdf("results/benchmark_plots.pdf",width=12,height=9,useDingbats=FALSE)
cols <- c("#237b83","#cf6238","#354269")
par(mfrow=c(2,3),mar=c(4,4,3,1))
for(ds in c("expert","clinvar")) for(metric in c("binary","macro3","macro5")){
  d <- a[a$dataset==ds,]
  tab <- xtabs(reformulate(c("model","prompt"),response=metric),d)
  tab[xtabs(~model+prompt,d)==0] <- NA
  par(mar=c(4,8,3,1))
  plot(0,0,xlim=c(0,1),ylim=c(0,nrow(tab)+1),type="n",yaxt="n",ylab="",xlab="F1",main=paste(ds,metric))
  axis(2,seq_len(nrow(tab)),rownames(tab),las=1,cex.axis=.77)
  abline(h=seq_len(nrow(tab)),col="grey92")
  for(i in seq_len(ncol(tab))) points(tab[,i],seq_len(nrow(tab)),pch=14+i,col=cols[i])
  legend("bottomright",legend=colnames(tab),col=cols,pch=15:17,bty="n",cex=.7)
}
par(mfrow=c(2,4),mar=c(4,4,3,1))
for(m in unique(b$model)){
 d <- b[b$model==m,]
 plot(0,0,xlim=c(0,1),ylim=c(0,1),type="n",xlab="Temperature",ylab="Binary F1",main=m)
 for(j in 1:2){
   w <- d[d$prompt==c("basic","sop")[j],]
   lines(w$temperature,w$binary,type="b",col=cols[j],pch=15+j)
 }
 legend("bottomleft",c("Basic","SOP"),col=cols[1:2],pch=16:17,bty="n")
}
par(mfrow=c(3,4),mar=c(4,4,3,1))
for(m in unique(e$model)){
 d <- subset(e,model==m & prompt!="basic" & !is.na(score))
 if(!nrow(d)) next
 plot(d$reference_score,as.numeric(d$score),xlab="Expert score",ylab="Predicted score",main=m,pch=16,col="#237b8377")
 abline(lm(as.numeric(score)~reference_score,data=d),col=cols[2])
}
par(mfrow=c(5,5),mar=c(2,3,2,1))
for(d in split(conf,conf$dataset)) for(g in split(d,interaction(d$model,d$prompt,drop=TRUE))){
 q <- xtabs(Freq~reference+predicted,g)
 image(1:5,1:5,t(q[5:1,]),axes=FALSE,xlab="",ylab="",col=colorRampPalette(c("white","#68b7b9"))(60),
       main=paste(g$dataset[1],g$model[1],g$prompt[1]),cex.main=.75)
 for(k in 1:5) text(1:5,k,q[6-k,],cex=.65)
 axis(1,1:5,names(z)[-1],cex.axis=.65)
 axis(2,1:5,rev(names(z)[-1]),las=1,cex.axis=.65)
}
par(mfrow=c(1,1),mar=c(4,4,3,1))
boxplot(z[-1],col="#cfe8e7",ylab="Mean F1",main="Category-level F1 by model",outline=FALSE)
set.seed(1)
stripchart(z[-1],vertical=TRUE,method="jitter",add=TRUE,pch=16,col=cols[1])
dev.off()
