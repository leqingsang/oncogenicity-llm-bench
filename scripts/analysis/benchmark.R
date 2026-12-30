# Run from the repository root with Rscript --vanilla scripts/analysis/benchmark.R
options(stringsAsFactors=FALSE)
out <- "results/summary_tables"
dir.create(out,recursive=TRUE,showWarnings=FALSE)
save_table <- function(x,file) write.csv(x,file.path(out,paste0(file,".csv")),row.names=FALSE,na="")
read <- function(path) read.csv(paste0(path,".csv"),na.strings=c("","NA"))
pred <- function(name) read(file.path("results/predictions",name))
labels <- c("Oncogenic","Likely Oncogenic","VUS","Likely Benign","Benign")
ref <- rbind(read("data/expert_consensus_94"),read("data/clinvar_746"))
stopifnot(nrow(ref)==840,!anyDuplicated(ref$entry_id),all(ref$reference_label %in% labels))
join <- function(x) {
  idx <- match(x$entry_id,ref$entry_id)
  stopifnot(!anyNA(idx),all(is.na(x$predicted_label)|x$predicted_label %in% labels))
  x$dataset <- sub("_.*","",x$entry_id)
  x$truth <- match(ref$reference_label[idx],labels)
  x$prediction <- match(x$predicted_label,labels)
  x$reference_score <- ref$reference_score[idx]
  x
}
s <- transform(pred("svoc"),model="SVOC",prompt="none",valid=1)
x <- join(rbind(pred("expert"),pred("clinvar"),s))
tdata <- join(pred("temperature"))
stopifnot(nrow(x)==21000,nrow(tdata)==9024,!anyDuplicated(x[c("entry_id","model","prompt")]),
 !anyDuplicated(tdata[c("entry_id","model","prompt","temperature")]))
metrics <- function(d) {
  n <- if(d$dataset[1]=="expert") 94 else 746
  stopifnot(nrow(d)==n,all(d$valid==!is.na(d$prediction)))
  one <- function(k) {
    y <- d$truth %in% k
    p <- d$prediction %in% k
    if (!any(y)) return(NA_real_)
    2*sum(y&p)/(sum(y)+sum(p))
  }
  byclass <- sapply(1:5,one)
  tp <- sum(d$truth<=2 & d$prediction %in% 1:2)
  data.frame(n=n,valid_rate=mean(d$valid),precision=tp/max(1,sum(d$prediction %in% 1:2)),
    recall=tp/sum(d$truth<=2),binary=one(1:2),macro3=mean(c(one(1:2),one(3),one(4:5)),na.rm=TRUE),
    macro5=mean(byclass,na.rm=TRUE),O=byclass[1],LO=byclass[2],VUS=byclass[3],LB=byclass[4],B=byclass[5])
}
grouped <- function(d,cols,fn) do.call(rbind,lapply(split(d,d[cols],drop=TRUE),
  function(z){u <- fn(z); cbind(z[rep(1,nrow(u)),cols,drop=FALSE],u)}))
keys <- c("dataset","model","prompt")
a <- grouped(x,keys,metrics)
b <- grouped(tdata,c(keys,"temperature"),metrics)
stopifnot(nrow(a)==50,nrow(b)==96)
save_table(a,"primary_metrics")
save_table(b,"temperature_metrics")
fit <- lm(binary~model+prompt+factor(temperature),data=b)
tests <- drop1(fit,test="F")[-1,]
save_table(data.frame(term=rownames(tests),tests,LogWorth=-log10(tests[["Pr(>F)"]])),"temperature_effects")
print(tests)
e <- subset(x,dataset=="expert")
vec <- split(e,interaction(e$model,e$prompt,drop=TRUE))
binary <- function(z) ifelse(is.na(z),NA,z<=2)
id <- ref$entry_id[startsWith(ref$entry_id,"expert_")]
mat <- cbind(expert=binary(match(ref$reference_label[match(id,ref$entry_id)],labels)),
  sapply(vec,function(d) binary(d$prediction[match(id,d$entry_id)])))
agree <- (crossprod(mat==1 & !is.na(mat))+crossprod(mat==0 & !is.na(mat)))/length(id)
save_table(data.frame(system=rownames(agree),agree),"agreement")
corr <- function(d) {
  d$score <- as.numeric(d$score)
  v <- d[complete.cases(d$score,d$reference_score),]
  ok <- nrow(v)>2 && sd(v$score)>0
  data.frame(pairs=nrow(v),pearson=if(ok) cor(v$score,v$reference_score) else NA,
    spearman=if(ok) cor(v$score,v$reference_score,method="spearman") else NA)
}
save_table(grouped(subset(e,prompt!="basic"),"model",corr),"score_correlations")
conf <- grouped(x,keys,function(d) as.data.frame(table(reference=factor(d$truth,levels=1:5,labels=labels),
  predicted=factor(d$prediction,levels=1:5,labels=labels))))
save_table(conf,"valid_confusion")
z <- aggregate(cbind(O,LO,VUS,LB,B)~model,subset(a,model!="SVOC"),mean)
save_table(z,"category_f1")
ft <- friedman.test(as.matrix(z[-1]))
print(ft)
save_table(data.frame(chi2=ft$statistic,df=ft$parameter,p=ft$p.value),"friedman")
pw <- do.call(rbind,combn(names(z)[-1],2,function(k) {
 delta <- z[[k[1]]]-z[[k[2]]]
 data.frame(first=k[1],second=k[2],median_difference=median(delta),
   p=wilcox.test(delta,exact=FALSE)$p.value)
},simplify=FALSE))
pw$adjusted_p <- p.adjust(pw$p,"BH")
save_table(pw,"pairwise")
